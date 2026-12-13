//! Inkling-2-Mini on the device (package R4 of `docs/RUST-PLAN.md`): dimensions and visit plan, the checkpoint by
//! mmap, small parameters to fp32, expert repack, upload into the arena, and the memory plan of `Engine::alloc`, all
//! in the C++ engine's order (native 0.2.0 @ 66fe353) so that gate E1 compares one dump line by line; and the DSpark
//! drafter's files on the host ([`drafter`], package R8).
//!
//! `unsafe` appears once, for the weight mmap ([`Checkpoint::open`]); the crate denies it everywhere else.
#![deny(unsafe_code)]

mod checkpoint;
pub mod dflash2;
pub mod dims;
pub mod drafter;
pub mod dump;
mod error;
pub mod nsa_kv;
pub mod photon;
pub mod plan;
pub mod repack;
pub mod target_photon;
mod weights;

pub use checkpoint::{CHECKPOINT_FILE, Checkpoint, Tensor};
pub use error::{ModelError, Result};
pub use plan::{
    Activations, Alloc, DEFAULT_MAX_SESSION_TOKENS, GateTailW, KPT, KPT_SLACK_PAGES, MemConfig, NsaKvBuffers,
    NsaKvPlan, TargetPhotonBuffers, TargetPhotonPlan, decode_chunks_cap, pa_items_per_tile_cap, pa_max_splits_cap,
    pa_pieces_cap,
};
pub use weights::{
    Controller, ExpertFmt, ExpertW, LayerW, WEIGHTS_BYTES_ESTIMATE, WeightRegion, Weights, interleave_msg_queries,
    nvfp4_factors, transpose_gate,
};
