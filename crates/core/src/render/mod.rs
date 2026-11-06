pub mod docx;
pub mod pdf;

/// Metadata rendered into the document header.
#[derive(Debug, Clone)]
pub struct DocumentMeta {
    pub title: String,
    pub duration: f64,
    /// Which whisper model produced the text, by its [`crate::model_store::Model::id`].
    /// Named in the header because accuracy differs a lot between sizes.
    pub model: String,
    pub backend: String,
    /// Whether the user supplied a vocabulary prompt. Named in the header so a
    /// reviewer knows the names and acronyms were nudged, not recognised cold.
    pub vocabulary_used: bool,
}

#[derive(Debug)]
pub enum RenderError {
    Docx(String),
    Pdf(String),
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RenderError::Docx(m) => write!(f, "could not build the Word document: {m}"),
            RenderError::Pdf(m) => write!(f, "could not build the PDF: {m}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// Shared disclaimer. Machine output is never presented as verified.
pub fn subtitle(meta: &DocumentMeta) -> String {
    format!(
        "Duração {} · transcrição automática (modelo {}, {}{}) · texto não revisto — \
verificar nomes, valores e votações contra o áudio original.",
        crate::reflow::format_timestamp(meta.duration),
        meta.model,
        meta.backend,
        if meta.vocabulary_used {
            ", com vocabulário fornecido"
        } else {
            ""
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(vocabulary_used: bool) -> DocumentMeta {
        DocumentMeta {
            title: "t".into(),
            duration: 61.0,
            model: "large-v3".into(),
            backend: "CPU (2 threads)".into(),
            vocabulary_used,
        }
    }

    #[test]
    fn subtitle_names_the_model_before_the_backend() {
        let s = subtitle(&meta(false));
        assert!(s.contains("(modelo large-v3, CPU (2 threads))"), "{s}");
    }

    #[test]
    fn subtitle_says_when_a_vocabulary_was_supplied() {
        assert!(subtitle(&meta(true)).contains("com vocabulário"));
    }

    #[test]
    fn subtitle_is_silent_about_vocabulary_when_none_was_supplied() {
        assert!(!subtitle(&meta(false)).contains("vocabulário"));
    }
}
