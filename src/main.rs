use img_prompt::{FoundationModelEnhancer, router};
use std::{error::Error, net::SocketAddr, num::ParseIntError};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut bind_address = std::env::var("IMG_PROMPT_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8000".to_owned())
        .parse::<SocketAddr>()?;
    let argument_port = parse_port_argument(std::env::args().skip(1))?;
    let environment_port = std::env::var("IMG_PROMPT_PORT").ok();
    if let Some(port) = select_port(argument_port, environment_port.as_deref())? {
        bind_address.set_port(port);
    }
    let listener = tokio::net::TcpListener::bind(bind_address).await?;
    let app = router(FoundationModelEnhancer);

    println!("img-prompt listening on http://{bind_address}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn parse_port_argument(
    arguments: impl IntoIterator<Item = String>,
) -> Result<Option<u16>, Box<dyn Error>> {
    let mut args = arguments.into_iter();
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

fn select_port(
    argument_port: Option<u16>,
    environment_port: Option<&str>,
) -> Result<Option<u16>, ParseIntError> {
    match argument_port {
        Some(port) => Ok(Some(port)),
        None => environment_port.map(str::parse).transpose(),
    }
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

#[cfg(test)]
mod tests {
    use super::{parse_port_argument, select_port};

    #[test]
    fn given_supported_port_forms_when_parsed_then_returns_port() {
        let arguments = [
            "--port".to_owned(),
            "9001".to_owned(),
            "--port=9002".to_owned(),
        ];

        assert_eq!(parse_port_argument(arguments).unwrap(), Some(9002));
    }

    #[test]
    fn given_no_port_argument_when_parsed_then_returns_none() {
        let arguments: [String; 0] = [];

        assert_eq!(parse_port_argument(arguments).unwrap(), None);
    }

    #[test]
    fn given_port_option_without_value_when_parsed_then_returns_error() {
        assert!(parse_port_argument(["--port".to_owned()]).is_err());
    }

    #[test]
    fn given_command_line_and_environment_ports_when_selected_then_command_line_wins() {
        assert_eq!(select_port(Some(9001), Some("9002")).unwrap(), Some(9001));
    }

    #[test]
    fn given_only_environment_port_when_selected_then_uses_environment_port() {
        assert_eq!(select_port(None, Some("9002")).unwrap(), Some(9002));
    }

    #[test]
    fn given_no_port_override_when_selected_then_leaves_default_unchanged() {
        assert_eq!(select_port(None, None).unwrap(), None);
    }

    #[test]
    fn given_invalid_environment_port_without_argument_when_selected_then_returns_error() {
        assert!(select_port(None, Some("invalid")).is_err());
    }
}
