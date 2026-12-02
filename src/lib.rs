use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use foundation_models::{
    FMError, LanguageModelSession, SystemLanguageModel, async_api::AsyncSession,
};
use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

const MAX_PROMPT_CHARS: usize = 8_000;
const MAX_REQUEST_BYTES: usize = 64 * 1024;
const GENERATION_TIMEOUT_SECS: u64 = 60;
const GENERATION_TIMEOUT: Duration = Duration::from_secs(GENERATION_TIMEOUT_SECS);

#[derive(Debug, Deserialize)]
struct EnhanceRequest {
    prompt: String,
}

#[derive(Serialize)]
struct EnhanceResponse {
    enhanced_prompt: String,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[derive(Clone, Debug)]
pub enum ModelError {
    Unavailable(String),
    GuardrailViolation,
    Generation(String),
    Timeout,
}

pub trait PromptEnhancer: Send + Sync {
    fn enhance<'a>(
        &'a self,
        prompt: String,
    ) -> Pin<Box<dyn Future<Output = Result<String, ModelError>> + Send + 'a>>;
}

pub struct FoundationModelEnhancer;

impl PromptEnhancer for FoundationModelEnhancer {
    fn enhance<'a>(
        &'a self,
        prompt: String,
    ) -> Pin<Box<dyn Future<Output = Result<String, ModelError>> + Send + 'a>> {
        Box::pin(enhance_prompt(prompt))
    }
}

pub fn router(enhancer: impl PromptEnhancer + 'static) -> Router {
    let enhancer: Arc<dyn PromptEnhancer> = Arc::new(enhancer);

    Router::new()
        .route("/health", get(health))
        .route("/enhance", post(enhance))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(enhancer)
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn enhance(
    State(enhancer): State<Arc<dyn PromptEnhancer>>,
    request: Result<Json<EnhanceRequest>, JsonRejection>,
) -> impl IntoResponse {
    let Json(request) = match request {
        Ok(request) => request,
        Err(error) => {
            return (
                error.status(),
                Json(ErrorResponse {
                    error: "Request body must be valid JSON with a prompt field.".to_owned(),
                }),
            )
                .into_response();
        }
    };

    if let Err(message) = validate_prompt(&request.prompt) {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse { error: message }),
        )
            .into_response();
    }

    match enhancer.enhance(request.prompt).await {
        Ok(enhanced_prompt) => {
            (StatusCode::OK, Json(EnhanceResponse { enhanced_prompt })).into_response()
        }
        Err(ModelError::Unavailable(message)) => {
            eprintln!("WARN /enhance: Foundation Models unavailable: {message}");
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse { error: message }),
            )
                .into_response()
        }
        Err(ModelError::GuardrailViolation) => {
            eprintln!("WARN /enhance: Foundation Models safety guardrails declined the prompt");
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse {
                    error: "Apple Foundation Models declined this prompt under its safety guardrails. Please revise the prompt and try again.".to_owned(),
                }),
            )
                .into_response()
        }
        Err(ModelError::Timeout) => {
            eprintln!("WARN /enhance: generation timed out after {GENERATION_TIMEOUT_SECS}s");
            (
                StatusCode::GATEWAY_TIMEOUT,
                Json(ErrorResponse {
                    error: format!(
                        "The on-device model did not respond within {GENERATION_TIMEOUT_SECS} seconds. Please try again."
                    ),
                }),
            )
                .into_response()
        }
        Err(ModelError::Generation(message)) => {
            eprintln!("ERROR /enhance: prompt generation failed: {message}");
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse { error: message }),
            )
                .into_response()
        }
    }
}

fn validate_prompt(prompt: &str) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Err("The prompt must not be empty.".to_owned());
    }
    if prompt.chars().count() > MAX_PROMPT_CHARS {
        return Err(format!(
            "The prompt must be at most {MAX_PROMPT_CHARS} characters."
        ));
    }
    Ok(())
}

fn is_guardrail_violation(error: &FMError) -> bool {
    matches!(error, FMError::GuardrailViolation(_))
        || error
            .message()
            .to_ascii_lowercase()
            .contains("safety guardrails were triggered")
}

async fn enhance_prompt(prompt: String) -> Result<String, ModelError> {
    if !SystemLanguageModel::is_available() {
        let availability = SystemLanguageModel::availability();
        eprintln!("WARN Foundation Models availability check: {availability:?}");
        return Err(ModelError::Unavailable(format!(
            "Apple Foundation Models is unavailable: {:?}",
            availability
        )));
    }

    let session = LanguageModelSession::with_instructions(
        "You enhance prompts for text-to-image generation with Z Image Turbo. Rewrite the user's description into one clear, visually rich prompt. Preserve the subject, intent, and every specified detail. Add only useful visual specificity, such as composition, lighting, color, materials, environment, and camera or rendering cues, that naturally follows from the request. Avoid contradictions, redundancy, negative prompts, and commentary. Do not invent text or logos. Return only the finished image prompt, with no preamble or quotation marks.",
    )
    .map_err(|error| {
        eprintln!("ERROR Foundation Models session initialization failed: {error:?}");
        ModelError::Generation("Could not start an Apple Foundation Models session.".to_owned())
    })?;

    let response = tokio::time::timeout(GENERATION_TIMEOUT, async {
        AsyncSession::new(&session)
            .respond(prompt.as_str())
            .map_err(|error| {
                eprintln!("ERROR Foundation Models response preparation failed: {error:?}");
                ModelError::Generation("Could not prepare the prompt for the model.".to_owned())
            })?
            .await
            .map_err(|error| {
                if is_guardrail_violation(&error) {
                    eprintln!("WARN Foundation Models safety guardrails were triggered");
                    return ModelError::GuardrailViolation;
                }
                eprintln!("ERROR Foundation Models generation failed: {error:?}");
                ModelError::Generation(
                    "The on-device model could not generate an enhanced prompt.".to_owned(),
                )
            })
    })
    .await
    .map_err(|_| ModelError::Timeout)??;

    let enhanced_prompt = response.content;
    if enhanced_prompt.trim().is_empty() {
        eprintln!("ERROR Foundation Models returned an empty prompt");
        return Err(ModelError::Generation(
            "The model returned an empty prompt.".to_owned(),
        ));
    }
    Ok(enhanced_prompt)
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_PROMPT_CHARS, ModelError, PromptEnhancer, is_guardrail_violation, router,
        validate_prompt,
    };
    use axum::{
        Router,
        body::{Body, to_bytes},
        http::{Method, Request, StatusCode},
        response::Response,
    };
    use foundation_models::{ErrorMessage, FMError};
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use tower::ServiceExt;

    #[derive(Clone)]
    struct TestEnhancer {
        result: Result<String, ModelError>,
        calls: Arc<AtomicUsize>,
    }

    impl TestEnhancer {
        fn new(result: Result<String, ModelError>) -> Self {
            Self {
                result,
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl PromptEnhancer for TestEnhancer {
        fn enhance<'a>(
            &'a self,
            _prompt: String,
        ) -> Pin<Box<dyn Future<Output = Result<String, ModelError>> + Send + 'a>> {
            let result = self.result.clone();
            let calls = Arc::clone(&self.calls);
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                result
            })
        }
    }

    async fn post_enhance(app: Router, body: &str) -> Response {
        app.oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/enhance")
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap()
    }

    #[test]
    fn given_typed_guardrail_error_when_classified_then_returns_true() {
        assert!(is_guardrail_violation(&FMError::GuardrailViolation(
            ErrorMessage::new("guardrail violation"),
        )));
    }

    #[test]
    fn given_unknown_guardrail_error_when_classified_then_returns_true() {
        assert!(is_guardrail_violation(&FMError::Unknown {
            code: -99,
            message: ErrorMessage::new("The model's safety guardrails were triggered."),
        }));
    }

    #[test]
    fn given_unrelated_generation_error_when_classified_then_returns_false() {
        assert!(!is_guardrail_violation(&FMError::Unknown {
            code: -1,
            message: ErrorMessage::new("Generation failed."),
        }));
    }

    #[test]
    fn given_whitespace_when_validating_prompt_then_returns_error() {
        assert!(validate_prompt(" \n\t ").is_err());
    }

    #[test]
    fn given_prompt_at_limit_when_validating_prompt_then_accepts_it() {
        assert!(validate_prompt(&"a".repeat(MAX_PROMPT_CHARS)).is_ok());
    }

    #[test]
    fn given_prompt_over_limit_when_validating_prompt_then_returns_error() {
        assert!(validate_prompt(&"a".repeat(MAX_PROMPT_CHARS + 1)).is_err());
    }

    #[tokio::test]
    async fn given_health_request_when_served_then_returns_ok_status() {
        let app = router(TestEnhancer::new(Ok("unused".to_owned())));
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&body[..], br#"{"status":"ok"}"#);
    }

    #[tokio::test]
    async fn given_invalid_json_when_enhancing_then_returns_bad_request() {
        let app = router(TestEnhancer::new(Ok("unused".to_owned())));

        let response = post_enhance(app, "{").await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn given_missing_prompt_when_enhancing_then_returns_unprocessable_entity() {
        let app = router(TestEnhancer::new(Ok("unused".to_owned())));

        let response = post_enhance(app, "{}").await;

        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn given_invalid_prompt_when_enhancing_then_returns_bad_request_without_model_call() {
        let enhancer = TestEnhancer::new(Ok("unused".to_owned()));
        let calls = Arc::clone(&enhancer.calls);

        let response = post_enhance(router(enhancer), r#"{"prompt":"  "}"#).await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn given_valid_prompt_when_enhancing_then_returns_model_result() {
        let enhancer = TestEnhancer::new(Ok("enhanced prompt".to_owned()));
        let calls = Arc::clone(&enhancer.calls);

        let response = post_enhance(router(enhancer), r#"{"prompt":"a fox"}"#).await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&body[..], br#"{"enhanced_prompt":"enhanced prompt"}"#);
    }

    #[tokio::test]
    async fn given_model_errors_when_enhancing_then_maps_to_http_statuses() {
        let cases = [
            (
                ModelError::GuardrailViolation,
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (
                ModelError::Generation("generation failed".to_owned()),
                StatusCode::BAD_GATEWAY,
            ),
            (
                ModelError::Unavailable("model unavailable".to_owned()),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (ModelError::Timeout, StatusCode::GATEWAY_TIMEOUT),
        ];

        for (error, expected_status) in cases {
            let app = router(TestEnhancer::new(Err(error)));
            let response = post_enhance(app, r#"{"prompt":"a fox"}"#).await;

            assert_eq!(response.status(), expected_status);
        }
    }
}
