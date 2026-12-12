//! API-level tests for thinking budget, soft landing (`0070`/`0078`), adaptive effort (`0079`),
//! and KV-prefix invariance between `reasoning_effort="auto"` and `"max"`.

mod common;

use std::sync::Arc;

use common::{Fixture, fixture, reply};
use ink_api::{Frontend, Hooks, RequestMeta, Response, ServerConfig, ThinkConfig};
use ink_backend::MockBackend;

fn fixture_with_think(think: ThinkConfig) -> Fixture {
    let tok = common::mini_tokenizer();
    let backend = Arc::new(MockBackend::new());
    let cfg = ServerConfig {
        served_model_name: "inkling-2-mini".to_owned(),
        eos_token_id: u32::try_from(common::special(&tok, "<|content_model_end_sampling|>")).expect("eos id"),
        think,
        ..ServerConfig::default()
    };
    let fe = Frontend::new(Arc::clone(&tok), cfg, backend.clone(), Hooks::default()).expect("frontend");
    Fixture { tok, backend, fe }
}

#[tokio::test]
async fn reasoning_effort_auto_renders_bit_exact_identical_prompt_to_max() {
    let Fixture { tok, backend, fe } = fixture();
    backend.push(reply(&tok, "r1", "a1", 2));
    backend.push(reply(&tok, "r2", "a2", 2));

    let req_max = r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Solve x^2=4"}],"max_tokens":16384,"reasoning_effort":"max"}"#;
    let req_auto = r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Solve x^2=4"}],"max_tokens":16384,"reasoning_effort":"auto"}"#;

    let r1 = fe.chat(req_max, &RequestMeta::default(), |_| true).await;
    let r2 = fe.chat(req_auto, &RequestMeta::default(), |_| true).await;
    assert!(matches!(r1, Response::Json { status: 200, .. }));
    assert!(matches!(r2, Response::Json { status: 200, .. }));

    let subs = backend.submitted();
    assert_eq!(subs.len(), 2);
    assert_eq!(
        subs[0].prompt, subs[1].prompt,
        "reasoning_effort=\"auto\" must render bit-exact identical prompt to \"max\" for KV prefix sharing"
    );
    assert!(
        subs[0].think.is_none(),
        "explicit max with default config leaves think unset"
    );
    let auto_think = subs[1].think.as_ref().expect("explicit auto activates ThinkControl");
    assert_eq!(auto_think.think_budget, 1024);
    let adapt = auto_think.adaptive.as_ref().expect("adaptive ladder present");
    assert_eq!(adapt.tiers, vec![1024, 4096, 12_288]);
    assert_eq!(
        subs[1].max_new_tokens, 16_384,
        "answer_max never clamped below max_tokens (0078)"
    );
}

#[tokio::test]
async fn adaptive_min_budget_and_auto_think_landing_and_explicit_effort_rules() {
    let Fixture { tok, backend, fe } = fixture_with_think(ThinkConfig {
        auto_think_landing: true,
        auto_answer_reserve: 4096,
        adaptive_effort: true,
        loop_guard: true,
        ..ThinkConfig::default()
    });
    for _ in 0..4 {
        backend.push(reply(&tok, "r", "a", 2));
    }

    // 1) Omitted reasoning_effort with server adaptive_effort=true -> adaptive ladder with adaptive_min_budget=4096
    let r1 = fe
        .chat(
            r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"max_tokens":32768,"adaptive_min_budget":4096}"#,
            &RequestMeta::default(),
            |_| true,
        )
        .await;
    assert!(matches!(r1, Response::Json { status: 200, .. }));

    // 2) Explicit reasoning_effort="medium" stays non-adaptive, gets auto_think_landing (28672) without clamping max_new_tokens
    let r2 = fe
        .chat(
            r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"max_tokens":32768,"reasoning_effort":"medium"}"#,
            &RequestMeta::default(),
            |_| true,
        )
        .await;
    assert!(matches!(r2, Response::Json { status: 200, .. }));

    // 3) Explicit thinking_budget=6000 overrides landing and adaptive ladder
    let r3 = fe
        .chat(
            r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"max_tokens":32768,"thinking_budget":6000}"#,
            &RequestMeta::default(),
            |_| true,
        )
        .await;
    assert!(matches!(r3, Response::Json { status: 200, .. }));

    // 4) Explicit reasoning_effort="none" disables thinking controls completely
    let r4 = fe
        .chat(
            r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"max_tokens":32768,"reasoning_effort":"none"}"#,
            &RequestMeta::default(),
            |_| true,
        )
        .await;
    assert!(matches!(r4, Response::Json { status: 200, .. }));

    let subs = backend.submitted();
    assert_eq!(subs.len(), 4);

    let t1 = subs[0].think.as_ref().expect("adaptive active");
    assert_eq!(t1.think_budget, 4096);
    assert!(t1.loop_guard);
    assert_eq!(t1.adaptive.as_ref().expect("ladder").tiers, vec![4096, 28_672]);

    let t2 = subs[1].think.as_ref().expect("auto_think_landing active");
    assert!(t2.adaptive.is_none(), "explicit medium is never turned adaptive");
    assert_eq!(t2.think_budget, 28_672);
    assert_eq!(subs[1].max_new_tokens, 32_768);
    assert!(t2.think_warn1_at > 0 && t2.think_warn2_at > t2.think_warn1_at);

    let t3 = subs[2].think.as_ref().expect("explicit thinking_budget");
    assert!(t3.adaptive.is_none());
    assert_eq!(t3.think_budget, 6000);
    assert_eq!(t3.think_warn1_at, 3600);
    assert_eq!(t3.think_warn2_at, 5100);

    assert!(subs[3].think.is_none(), "reasoning_effort=none disables think controls");
}

#[tokio::test]
async fn negative_or_malformed_think_params_are_refused_with_400() {
    let Fixture { fe, .. } = fixture();
    for bad in [
        r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"thinking_budget":-5}"#,
        r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"thinking_budget":"abc"}"#,
        r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"adaptive_min_budget":-1}"#,
        r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hi"}],"adaptive_min_budget":"nope"}"#,
    ] {
        let resp = fe.chat(bad, &RequestMeta::default(), |_| true).await;
        assert!(
            matches!(resp, Response::Json { status: 400, .. }),
            "expected 400 for {bad}, got {resp:?}"
        );
    }
}
