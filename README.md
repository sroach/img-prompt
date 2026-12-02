# img-prompt

A local HTTP API that enhances image-generation prompts using Apple's on-device Foundation Models through the `foundation-models` Rust crate.

## Requirements

- macOS 26 or later, with the Xcode 26 SDK (or later) available to build the `foundation-models` crate.
- A Mac eligible for Apple Intelligence, with Apple Intelligence enabled and its on-device model ready.
- Rust and Cargo.

## Run

```sh
cargo run --release
```

The service listens on `127.0.0.1:8000` by default. Override the port with `--port`, for example `cargo run --release -- --port 9002`; the argument takes precedence over `IMG_PROMPT_PORT`. Set `IMG_PROMPT_PORT` to override the default port when a command-line argument is not provided. Set `IMG_PROMPT_BIND` to change the bind address; it must use `IP:port` syntax (for example, `0.0.0.0:8000` or `[::1]:8000`), not a hostname or bare IP. The selected port replaces the address's port. It binds to loopback by default so it is only reachable from the local machine. The service shuts down gracefully on Ctrl-C (SIGINT) or SIGTERM, draining in-flight requests.

## API

`GET /health` returns `{"status":"ok"}`.

`POST /enhance` accepts a JSON prompt and returns the enhanced prompt:

```sh
curl http://127.0.0.1:8000/enhance \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red fox in a snowy forest"}'
```

```json
{"enhanced_prompt":"A red fox standing in a quiet snow-covered forest, framed by frost-dusted evergreens, soft winter light filtering through the trees, natural cinematic composition."}
```

The request prompt must contain 1–8,000 characters. Invalid JSON syntax returns HTTP 400; valid JSON with a missing or invalid `prompt` field can return HTTP 422, as can safety-guardrail refusals (which ask the client to revise the prompt). Model-unavailable conditions return HTTP 503; other generation failures return HTTP 502; a generation that exceeds the 60-second timeout returns HTTP 504. Apple Foundation Models runs on device and requires Apple Intelligence to be available and enabled.
