use thiserror::Error as ThisError;

/// Unified error type for the polybot system.
#[derive(Debug, ThisError)]
pub enum Error {
    #[error("config error: {0}")]
    Config(String),

    #[error("websocket error: {0}")]
    WebSocket(String),

    #[error("execution error: {0}")]
    Execution(String),

    #[error("data error: {0}")]
    Data(String),

    #[error("redis error: {0}")]
    Redis(String),

    #[error("clickhouse error: {0}")]
    ClickHouse(String),
}

/// Convenience Result alias using the polybot Error type.
pub type Result<T> = std::result::Result<T, Error>;
