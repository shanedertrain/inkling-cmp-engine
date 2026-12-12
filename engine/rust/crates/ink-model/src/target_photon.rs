//! Opt-in Frozen-Backbone Target-PHOTON KV compression sidecar (`TFINKPH1` `.tpkv`) specification and loader.
//!
//! All 26.4B target weights remain frozen; Target-PHOTON adds a `6.13 MiB` distilled `MlpPooler` sidecar that
//! compresses selected global visits (`g0..g7` = visits `5, 11, 17, 23, 29, 35, 41, 47`) beyond an exact local window
//! `w_loc = 1,024` at `C:1` (`C = 8`) while keeping `sink_tokens = 64` exact sink tokens.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{ModelError, Result, invalid};
use crate::plan::FULL_VISITS;

/// Target-PHOTON global-visit compression profile for frozen Inkling-2-Mini.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// Tier 1 lossless (`0x2a`: Layer 11 visits `g1, g3, g5` = 3/8 global visits compressed; ~1.46x KV capacity).
    #[default]
    Lossless,
    /// Tier 2 balanced (`0x6c`: inner global visits `g2, g3, g5, g6` = 4/8 compressed; ~1.73x KV capacity).
    Balanced,
    /// Experimental all-8 (`0xff`: all 8 global visits compressed; maximum density upper bound).
    All8,
    /// Use the visit mask stored inside the `.tpkv` sidecar header verbatim.
    File,
}

impl Profile {
    /// Canonical lowercase profile name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
            Self::Balanced => "balanced",
            Self::All8 => "all8",
            Self::File => "file",
        }
    }
}

/// Binary magic bytes at offset `0..8` of a `.tpkv` sidecar.
pub const MAGIC: &[u8; 8] = b"TFINKPH1";
/// Sidecar header length in bytes.
pub const HEADER_BYTES: usize = 64;
/// Number of global KV heads stored in one `.tpkv` payload (`8 global visits x 8 KV heads`).
pub const N_HEADS_TOTAL: usize = 64;
/// Byte stride of one head's `MlpPooler` weights (`392 x 256` bytes, 256-byte aligned).
pub const HEAD_WEIGHT_STRIDE: usize = 100_352;
/// Total payload size in bytes (`64 x 100,352 = 6,422,528` bytes, ~6.13 MiB).
pub const PAYLOAD_BYTES: usize = N_HEADS_TOTAL * HEAD_WEIGHT_STRIDE;

/// Tier 1 lossless visit mask (`g1, g3, g5`: all 3 passes of Layer 11, visits `11, 23, 35`).
pub const LOSSLESS_VISIT_MASK: u8 = 0x2a;
/// Tier 2 balanced visit mask (`g2, g3, g5, g6`: inner global visits `17, 23, 35, 41`).
pub const BALANCED_VISIT_MASK: u8 = 0x6c;
/// Experimental all-8 visit mask (`g0..g7`: all 8 global visits).
pub const ALL8_VISIT_MASK: u8 = 0xff;

/// Verified Target-PHOTON specification parsed from a `.tpkv` header and profile selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetPhotonSpec {
    /// Selected visit profile.
    pub profile: Profile,
    /// Bitmask over the 8 global visits `g0..g7` (`bit g == 1` means global visit `g` is compressed).
    pub visit_mask: u8,
    /// Compression factor `C` (`2..=16`; canonical sidecars use `C = 8`).
    pub chunk_size: usize,
    /// Exact local window length (`1,024` tokens, matching Inkling-2-Mini's `d_rel` extent).
    pub w_loc: usize,
    /// Initial exact sink tokens kept uncompressed at coarse slots `[0..sink_tokens)` (must be a multiple of `C`).
    pub sink_tokens: usize,
}

impl TargetPhotonSpec {
    /// Parses a `64`-byte `TFINKPH1` header and applies `profile`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Invalid`] when the magic, version, dimensions, stride, alignment, or resolved visit mask
    /// is invalid.
    pub fn parse_header(hdr: &[u8; HEADER_BYTES], profile: Profile) -> Result<Self> {
        if &hdr[0..8] != MAGIC {
            return Err(invalid("target-photon sidecar", "bad magic (expected TFINKPH1)"));
        }
        let rd_u32 = |off: usize| u32::from_le_bytes(hdr[off..off + 4].try_into().expect("4-byte slice"));
        let rd_u64 = |off: usize| u64::from_le_bytes(hdr[off..off + 8].try_into().expect("8-byte slice"));

        let ver = rd_u32(8);
        let chunk_size = rd_u32(12) as usize;
        let w_loc = rd_u32(16) as usize;
        let sink_tokens = rd_u32(20) as usize;
        let file_head_mask = rd_u64(24);
        let n_heads = rd_u32(40) as usize;
        let stride = rd_u32(44) as usize;

        if ver != 1 {
            return Err(invalid(
                "target-photon sidecar",
                format!("unsupported version {ver} (expected 1)"),
            ));
        }
        if !(2..=16).contains(&chunk_size) || !1024usize.is_multiple_of(chunk_size) {
            return Err(invalid(
                "target-photon sidecar",
                format!("chunk_size {chunk_size} must divide 1024 and lie in 2..=16"),
            ));
        }
        if w_loc < 1024 || !w_loc.is_multiple_of(chunk_size) {
            return Err(invalid(
                "target-photon sidecar",
                format!("w_loc {w_loc} must be >= 1024 and divisible by chunk_size {chunk_size}"),
            ));
        }
        if !sink_tokens.is_multiple_of(chunk_size) {
            return Err(invalid(
                "target-photon sidecar",
                format!("sink_tokens {sink_tokens} must be divisible by chunk_size {chunk_size}"),
            ));
        }
        if n_heads != N_HEADS_TOTAL || stride != HEAD_WEIGHT_STRIDE {
            return Err(invalid(
                "target-photon sidecar",
                format!(
                    "unexpected head table ({n_heads} heads x {stride} B; expected {N_HEADS_TOTAL} x {HEAD_WEIGHT_STRIDE})"
                ),
            ));
        }

        let mut file_vmask = 0u8;
        for g in 0..FULL_VISITS {
            if ((file_head_mask >> (g * 8)) & 0xff) == 0xff {
                file_vmask |= 1u8 << g;
            }
        }
        let visit_mask = match profile {
            Profile::Lossless => LOSSLESS_VISIT_MASK,
            Profile::Balanced => BALANCED_VISIT_MASK,
            Profile::All8 => ALL8_VISIT_MASK,
            Profile::File => file_vmask,
        };
        if visit_mask == 0 {
            return Err(invalid(
                "target-photon sidecar",
                "resolved visit_mask is 0 (no compressed visits)",
            ));
        }

        Ok(Self {
            profile,
            visit_mask,
            chunk_size,
            w_loc,
            sink_tokens,
        })
    }

    /// Reads and validates a `.tpkv` file on disk, returning its parsed spec and `6.13 MiB` device-ready payload.
    ///
    /// # Errors
    ///
    /// Fails on I/O error, header validation error, or truncated payload.
    pub fn load_file(path: &Path, profile: Profile) -> Result<(Self, Vec<u8>)> {
        let io_err = |source| ModelError::Io {
            path: path.to_path_buf(),
            source,
        };
        let mut f = File::open(path).map_err(io_err)?;
        let mut hdr = [0u8; HEADER_BYTES];
        f.read_exact(&mut hdr).map_err(io_err)?;
        let spec = Self::parse_header(&hdr, profile)?;
        let mut payload = vec![0u8; PAYLOAD_BYTES];
        f.read_exact(&mut payload).map_err(io_err)?;
        Ok((spec, payload))
    }

    /// Number of compressed global visits (`1..=8`).
    #[must_use]
    pub const fn n_compressed(self) -> usize {
        self.visit_mask.count_ones() as usize
    }

    /// Number of uncompressed global visits (`0..=7`).
    #[must_use]
    pub const fn n_uncompressed(self) -> usize {
        FULL_VISITS - self.n_compressed()
    }

    /// Whether global visit index `g_idx` (`0..8`) is compressed.
    #[must_use]
    pub const fn is_compressed_global(self, g_idx: usize) -> bool {
        g_idx < FULL_VISITS && ((self.visit_mask >> g_idx) & 1) != 0
    }

    /// Number of pooled chunk groups `[0 .. end_g)` eligible before position `pos`.
    #[must_use]
    pub const fn end_g(self, pos: usize) -> usize {
        if pos >= self.w_loc {
            (pos - self.w_loc) / self.chunk_size
        } else {
            0
        }
    }

    /// Number of coarse KV slots populated for `end_g` chunk groups.
    #[must_use]
    pub const fn coarse_count_from_end_g(self, end_g: usize) -> usize {
        let sink_g = self.sink_tokens / self.chunk_size;
        if end_g <= sink_g {
            end_g * self.chunk_size
        } else {
            self.sink_tokens + (end_g - sink_g)
        }
    }

    /// Number of coarse KV slots populated at position `pos`.
    #[must_use]
    pub const fn coarse_count(self, pos: usize) -> usize {
        self.coarse_count_from_end_g(self.end_g(pos))
    }

    /// First exact local key position retained uncompressed at position `pos`.
    #[must_use]
    pub const fn loc_lo(self, pos: usize) -> usize {
        self.end_g(pos) * self.chunk_size
    }

    /// Coarse KV pool page count guaranteed never to exhaust before `num_pages` logical global pages across `max_slots`.
    #[must_use]
    pub const fn coarse_pages_cap(self, num_pages: usize, max_slots: usize) -> usize {
        let sink_pad = self.sink_tokens.div_ceil(1024) + 1;
        num_pages.div_ceil(self.chunk_size) + max_slots * sink_pad
    }

    /// `log2(C)` logit weight added to pooled coarse keys (`k >= sink_tokens`) in log2 softmax space.
    #[must_use]
    pub fn log2_c(self) -> f32 {
        (self.chunk_size as f32).log2()
    }

    /// Effective bytes per logical global page (amortized across uncompressed + `1/C` compressed visits) for budget
    /// reporting and headroom sizing.
    #[must_use]
    pub fn effective_page_bytes(self, kv_fp8: bool) -> u64 {
        let elem = if kv_fp8 { 1u64 } else { 2u64 };
        let one_visit_page = 2 * (crate::plan::PAGE_ELEMS as u64) * elem;
        let full = self.n_uncompressed() as u64 * one_visit_page;
        let comp = (self.n_compressed() as u64 * one_visit_page).div_ceil(self.chunk_size as u64);
        full + comp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_hdr(c: u32, w_loc: u32, sink: u32, head_mask: u64) -> [u8; HEADER_BYTES] {
        let mut h = [0u8; HEADER_BYTES];
        h[0..8].copy_from_slice(MAGIC);
        h[8..12].copy_from_slice(&1u32.to_le_bytes());
        h[12..16].copy_from_slice(&c.to_le_bytes());
        h[16..20].copy_from_slice(&w_loc.to_le_bytes());
        h[20..24].copy_from_slice(&sink.to_le_bytes());
        h[24..32].copy_from_slice(&head_mask.to_le_bytes());
        h[40..44].copy_from_slice(&(N_HEADS_TOTAL as u32).to_le_bytes());
        h[44..48].copy_from_slice(&(HEAD_WEIGHT_STRIDE as u32).to_le_bytes());
        h
    }

    #[test]
    fn parses_profiles_and_visit_masks() {
        let h = make_hdr(8, 1024, 64, 0x0000_ff00_ff00_ff00);
        let loss = TargetPhotonSpec::parse_header(&h, Profile::Lossless).unwrap();
        assert_eq!(loss.visit_mask, 0x2a);
        assert_eq!(loss.n_compressed(), 3);
        assert_eq!(loss.n_uncompressed(), 5);
        assert_eq!(loss.log2_c(), 3.0);
        for g in 0..8 {
            assert_eq!(loss.is_compressed_global(g), matches!(g, 1 | 3 | 5));
        }

        let bal = TargetPhotonSpec::parse_header(&h, Profile::Balanced).unwrap();
        assert_eq!(bal.visit_mask, 0x6c);
        assert_eq!(bal.n_compressed(), 4);
        for g in 0..8 {
            assert_eq!(bal.is_compressed_global(g), matches!(g, 2 | 3 | 5 | 6));
        }

        let all8 = TargetPhotonSpec::parse_header(&h, Profile::All8).unwrap();
        assert_eq!(all8.visit_mask, 0xff);
        assert_eq!(all8.n_compressed(), 8);
        assert_eq!(all8.n_uncompressed(), 0);

        let from_file = TargetPhotonSpec::parse_header(&h, Profile::File).unwrap();
        assert_eq!(from_file.visit_mask, 0x2a);
    }

    #[test]
    fn coarse_counts_and_exact_short_window() {
        let h = make_hdr(8, 1024, 64, 0x0000_ff00_ff00_ff00);
        let s = TargetPhotonSpec::parse_header(&h, Profile::Lossless).unwrap();
        assert_eq!(s.end_g(0), 0);
        assert_eq!(s.end_g(1023), 0);
        assert_eq!(s.end_g(1024), 0);
        assert_eq!(s.end_g(1031), 0);
        assert_eq!(s.coarse_count(1023), 0);
        assert_eq!(s.loc_lo(1023), 0);
        assert_eq!(s.end_g(1032), 1);
        assert_eq!(s.coarse_count(1032), 8);
        assert_eq!(s.loc_lo(1032), 8);
        assert_eq!(s.end_g(1088), 8);
        assert_eq!(s.coarse_count(1088), 64);
        assert_eq!(s.end_g(1096), 9);
        assert_eq!(s.coarse_count(1096), 65);
        assert_eq!(s.coarse_count(262_144), 32_696);
        assert_eq!(s.coarse_count(1_048_576), 131_000);
    }

    #[test]
    fn rejects_invalid_headers() {
        let mut bad = make_hdr(8, 1024, 64, 0x0000_ff00_ff00_ff00);
        bad[0] = b'X';
        assert!(TargetPhotonSpec::parse_header(&bad, Profile::Lossless).is_err());

        let bad_c = make_hdr(3, 1024, 60, 0x0000_ff00_ff00_ff00);
        assert!(TargetPhotonSpec::parse_header(&bad_c, Profile::Lossless).is_err());

        let empty_mask = make_hdr(8, 1024, 64, 0);
        assert!(TargetPhotonSpec::parse_header(&empty_mask, Profile::File).is_err());
        assert!(TargetPhotonSpec::parse_header(&empty_mask, Profile::Lossless).is_ok());
    }
}
