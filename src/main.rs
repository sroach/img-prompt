use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, rejection::JsonRejection},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use foundation_models::{
    FMError, LanguageModelSession, SystemLanguageModel, async_api::AsyncSession,
};
use serde::{Deserialize, Serialize};
use std::{error::Error, net::SocketAddr, time::Duration};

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

enum ModelError {
    Unavailable(String),
    GuardrailViolation,
    Generation(String),
    Timeout,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut bind_address = std::env::var("IMG_PROMPT_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8000".to_owned())
        .parse::<SocketAddr>()?;
    if let Some(port) = parse_port_argument()? {
        bind_address.set_port(port);
    } else if let Ok(port) = std::env::var("IMG_PROMPT_PORT") {
        bind_address.set_port(port.parse()?);
    }
    let listener = tokio::net::TcpListener::bind(bind_address).await?;
    let app = Router::new()
        .route("/health", get(health))
        .route("/enhance", post(enhance))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES));

    println!("img-prompt listening on http://{bind_address}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn parse_port_argument() -> Result<Option<u16>, Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut port = None;

    while let Some(argument) = args.next() {
        let value = if argument == "--port" {
            args.next().ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "--port requires a value")
            })?
        } else if let Some(value) = argument.strip_prefix("--port=") {
            value.to_owned()
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("unknown argument: {argument}"),
            )
            .into());
        };

        port = Some(value.parse::<u16>()?);
    }

    Ok(port)
}

async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                let _ = signal.recv().await;
            }
            Err(error) => {
                eprintln!("WARN could not install SIGTERM handler: {error}");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }

    eprintln!("Shutdown signal received, draining connections");
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn enhance(request: Result<Json<EnhanceRequest>, JsonRejection>) -> impl IntoResponse {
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

    match enhance_prompt(request).await {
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

async fn enhance_prompt(request: EnhanceRequest) -> Result<String, ModelError> {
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
            .respond(request.prompt.as_str())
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
    use super::{MAX_PROMPT_CHARS, is_guardrail_violation, validate_prompt};
    use foundation_models::{ErrorMessage, FMError};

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
}
