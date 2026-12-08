//! Configuration, constants, and checkpoint helpers for Target-Anchored PHOTON DFlash2
//! (`arXiv:2512.20687v2` Section 2.1): 5-layer DFlash2 with SWA-2048 on layers `{0, 2, 4}` and
//! `1/C`-rate Target-Anchored Coarse Global E4M3 KV + bounded local window + `R = 4` `ContextConverter`
//! on layers `{1, 3}` (configurable `chunk_size` `C in 1..=32`, production targets `C = 8` and `C = 16`).
use std::fs;
use std::path::Path;

use safetensors::Dtype;
use serde::Deserialize;

use crate::checkpoint::Checkpoint;
use crate::dflash2::{CONFIG_FILE, GLOBAL_PAGE, GLOBAL_ROPE_THETA, HD, KVH, NLAYERS, ROPE_THETA};
use crate::error::{ModelError, Result, invalid};

/// Default PHOTON coarse chunk size (`C = 8` tokens per coarse latent).
pub const DEFAULT_CHUNK_C: usize = 8;
/// Minimum supported coarse chunk size.
pub const MIN_CHUNK_C: usize = 4;
/// Maximum supported coarse chunk size (matches `photon::MAX_CHUNK_C` in CUDA).
pub const MAX_CHUNK_C: usize = 32;
/// PHOTON `ContextConverter` virtual prefix vector count (`R = 4`).
pub const CONV_R: usize = 4;
/// Power-of-2 capacity of `LocalChunkRingBuffer` (`>= R + 2*C - 1 + BLK` for `C <= 16`).
pub const LOC_WIN: usize = 64;

/// Parsed `config.json` for a Target-Anchored PHOTON DFlash2 checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct PhotonConfig {
    /// Coarse chunk size (`C = 8` or `C = 16`, valid `4..=32`).
    pub chunk_size: usize,
    /// `ContextConverter` virtual prefix vector count (`R = 4`).
    pub converter_slots: usize,
    /// SWA RoPE base frequency (`10_000.0`).
    pub rope_theta: f32,
    /// Coarse/global RoPE base frequency (`1_000_000.0`).
    pub global_rope_theta: f32,
    /// Layer indices using Target-Anchored PHOTON Coarse+Local attention (default `[1, 3]`).
    pub photon_layers: Vec<usize>,
}

#[derive(Deserialize)]
struct RawInner {
    chunk_size: Option<usize>,
    converter_slots: Option<usize>,
    global_rope_theta: Option<f32>,
    photon_layers: Option<Vec<usize>>,
}

#[derive(Deserialize)]
struct RawConfig {
    drafter_arch: Option<String>,
    rope_theta: Option<f32>,
    global_rope_theta: Option<f32>,
    photon_config: Option<RawInner>,
    /// Backwards compatibility with Phase 1 `photon` checkpoints.
    recurphoton_config: Option<RawInner>,
}

impl PhotonConfig {
    /// Attempts to load a PHOTON config from `dir/config.json`.
    ///
    /// Returns `Ok(None)` when `config.json` is absent or does not declare `drafter_arch == "photon"`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError`] on unreadable files, malformed JSON, or invalid parameters.
    pub fn try_load(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join(CONFIG_FILE);
        if !path.exists() {
            return Ok(None);
        }
        let text = fs::read_to_string(&path).map_err(|source| ModelError::Io { path, source })?;
        Self::try_from_json(&text)
    }

    /// Parses a `config.json` string; returns `Ok(None)` for standard DFlash2 checkpoints.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Invalid`] if the PHOTON config is malformed or has unsupported dimensions.
    pub fn try_from_json(text: &str) -> Result<Option<Self>> {
        let raw: RawConfig = serde_json::from_str(text).map_err(|e| invalid("photon config.json", e.to_string()))?;
        let Some(arch) = raw.drafter_arch.as_deref() else {
            return Ok(None);
        };
        if arch != "photon" {
            return Ok(None);
        }
        let inner = raw.photon_config.or(raw.recurphoton_config);
        let chunk_size = inner.as_ref().and_then(|i| i.chunk_size).unwrap_or(DEFAULT_CHUNK_C);
        let converter_slots = inner.as_ref().and_then(|i| i.converter_slots).unwrap_or(CONV_R);
        let rope_theta = raw.rope_theta.unwrap_or(ROPE_THETA);
        let global_rope_theta = inner
            .as_ref()
            .and_then(|i| i.global_rope_theta)
            .or(raw.global_rope_theta)
            .unwrap_or(GLOBAL_ROPE_THETA);
        let photon_layers = inner
            .as_ref()
            .and_then(|i| i.photon_layers.clone())
            .unwrap_or_else(|| vec![1, 3]);

        if !(MIN_CHUNK_C..=MAX_CHUNK_C).contains(&chunk_size) {
            return Err(invalid(
                "photon config.json",
                format!("unsupported chunk_size {chunk_size}, expected {MIN_CHUNK_C}..={MAX_CHUNK_C}"),
            ));
        }
        if 2 * chunk_size - 1 > LOC_WIN {
            return Err(invalid(
                "photon config.json",
                format!("chunk_size {chunk_size} exceeds LocalChunkRingBuffer capacity {LOC_WIN}"),
            ));
        }
        if converter_slots != CONV_R {
            return Err(invalid(
                "photon config.json",
                format!("unsupported converter_slots {converter_slots}, expected {CONV_R}"),
            ));
        }
        if photon_layers.is_empty() || photon_layers.iter().any(|&l| l >= NLAYERS) {
            return Err(invalid(
                "photon config.json",
                format!("invalid photon_layers {photon_layers:?}, expected non-empty subset of 0..{NLAYERS}"),
            ));
        }

        Ok(Some(Self {
            chunk_size,
            converter_slots,
            rope_theta,
            global_rope_theta,
            photon_layers,
        }))
    }

    /// Returns `true` if layer `li` uses PHOTON Coarse+Local attention.
    #[must_use]
    pub fn is_photon_layer(&self, li: usize) -> bool {
        self.photon_layers.contains(&li)
    }

    /// Coarse pages needed per session for `max_ctx` tokens (`ceil(ceil(max_ctx / C) / 1024)`).
    #[must_use]
    pub fn coarse_pages_per_session(&self, max_ctx: usize) -> usize {
        let max_chunks = max_ctx.div_ceil(self.chunk_size);
        max_chunks.div_ceil(GLOBAL_PAGE).max(1)
    }

    /// Bytes of `CoarseDraftKvPool` E4M3 storage for `num_coarse_pages` pages across `num_coarse_layers`.
    #[must_use]
    pub fn coarse_kv_bytes(num_coarse_pages: usize, num_coarse_layers: usize) -> usize {
        // Per page per layer: K+V E4M3 (1 byte/elem) + K+V fp32 scales (4 bytes/head/slot)
        let per_page_layer = 2 * KVH * GLOBAL_PAGE * (HD + 4);
        num_coarse_layers * num_coarse_pages * per_page_layer
    }
}

/// Reads a tensor from `ck` as `Vec<f32>`, accepting either `F32` or `BF16` storage.
///
/// # Errors
///
/// Returns [`ModelError`] if the tensor is missing, has wrong element count, or unsupported dtype.
pub fn tensor_as_f32(ck: &Checkpoint, name: &str, elems: usize) -> Result<Vec<f32>> {
    let t = ck.tensor(name)?;
    match t.dtype {
        Dtype::F32 => {
            if t.bytes.len() != elems * 4 {
                return Err(invalid(
                    "photon tensor",
                    format!("{name}: {} bytes, expected {}", t.bytes.len(), elems * 4),
                ));
            }
            let mut out = Vec::with_capacity(elems);
            for &ch in t.bytes.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(ch));
            }
            Ok(out)
        }
        Dtype::BF16 => {
            if t.bytes.len() != elems * 2 {
                return Err(invalid(
                    "photon tensor",
                    format!("{name}: {} bytes, expected {}", t.bytes.len(), elems * 2),
                ));
            }
            let mut out = Vec::with_capacity(elems);
            for &ch in t.bytes.as_chunks::<2>().0 {
                let bits = u32::from(u16::from_le_bytes(ch)) << 16;
                out.push(f32::from_bits(bits));
            }
            Ok(out)
        }
        other => Err(invalid(
            "photon tensor",
            format!("{name}: unsupported dtype {other:?}, expected BF16 or F32"),
        )),
    }
}

/// Reads a tensor from `ck` as raw BF16 bytes, converting from F32 if needed.
///
/// # Errors
///
/// Returns [`ModelError`] if missing, wrong element count, or unsupported dtype.
pub fn tensor_as_bf16_bytes(ck: &Checkpoint, name: &str, elems: usize) -> Result<Vec<u8>> {
    let t = ck.tensor(name)?;
    match t.dtype {
        Dtype::BF16 => {
            if t.bytes.len() != elems * 2 {
                return Err(invalid(
                    "photon tensor",
                    format!("{name}: {} bytes, expected {}", t.bytes.len(), elems * 2),
                ));
            }
            Ok(t.bytes.to_vec())
        }
        Dtype::F32 => {
            if t.bytes.len() != elems * 4 {
                return Err(invalid(
                    "photon tensor",
                    format!("{name}: {} bytes, expected {}", t.bytes.len(), elems * 4),
                ));
            }
            let mut out = Vec::with_capacity(elems * 2);
            for &ch in t.bytes.as_chunks::<4>().0 {
                let bits = u32::from_le_bytes(ch);
                let rounding = 0x7fff + ((bits >> 16) & 1);
                let bf = ((bits.wrapping_add(rounding)) >> 16) as u16;
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(invalid(
            "photon tensor",
            format!("{name}: unsupported dtype {other:?}, expected BF16 or F32"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_photon_c8_and_c16_and_passes_kv_gate() {
        let j8 = r#"{
            "drafter_arch": "photon",
            "photon_config": {
                "chunk_size": 8,
                "converter_slots": 4,
                "photon_layers": [1, 3],
                "global_rope_theta": 1000000.0
            }
        }"#;
        let cfg8 = PhotonConfig::try_from_json(j8).unwrap().unwrap();
        assert_eq!(cfg8.chunk_size, 8);
        assert_eq!(cfg8.coarse_pages_per_session(262_144), 32);
        let gib8 = PhotonConfig::coarse_kv_bytes(504usize.div_ceil(8), 2) as f64 / 1_073_741_824.0;
        assert!(gib8 < 0.30, "C=8 expected < 0.30 GiB @ 504 pages, got {gib8:.4}");

        // Backwards-compatible parsing of Phase 1 Run B C=16 config
        let j16 = r#"{
            "drafter_arch": "photon",
            "recurphoton_config": {
                "arch": "photon",
                "chunk_size": 16,
                "converter_slots": 4,
                "photon_layers": [1, 3],
                "global_rope_theta": 1000000.0
            }
        }"#;
        let cfg16 = PhotonConfig::try_from_json(j16).unwrap().unwrap();
        assert_eq!(cfg16.chunk_size, 16);
        assert_eq!(cfg16.coarse_pages_per_session(262_144), 16);
        let gib16 = PhotonConfig::coarse_kv_bytes(504usize.div_ceil(16), 2) as f64 / 1_073_741_824.0;
        assert!(gib16 < 0.15, "C=16 expected < 0.15 GiB @ 504 pages, got {gib16:.4}");
    }

    #[test]
    fn standard_dflash2_config_returns_none() {
        let j = r#"{"layer_types": ["sliding_attention","full_attention","sliding_attention","full_attention","sliding_attention"]}"#;
        assert!(PhotonConfig::try_from_json(j).unwrap().is_none());
    }
}
