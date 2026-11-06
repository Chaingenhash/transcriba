use clap::Parser;
use std::path::PathBuf;
use transcriba_core::{decode, model_store, output, reflow, render, transcribe};

#[derive(Parser)]
#[command(
    name = "transcriba",
    about = "Transcribe an audio file to docx and pdf, fully offline"
)]
struct Args {
    /// Audio file to transcribe
    file: PathBuf,
    /// Language code, or "auto" to detect
    #[arg(long, default_value = "pt")]
    lang: String,
    /// Worker threads. Defaults to physical core count minus two.
    #[arg(long)]
    threads: Option<usize>,
    /// Names, acronyms and terms likely to be spoken, to steer recognition
    /// (for example "Contoso, SLA, CRM"). Only the first 200 words are used.
    #[arg(long)]
    vocabulary: Option<String>,
    /// Speech model: small (fastest), medium, large-v3-turbo or large-v3
    /// (most accurate). Downloaded once on first use.
    #[arg(long, default_value = model_store::Model::DEFAULT.id(), value_parser = parse_model)]
    model: model_store::Model,
}

fn parse_model(id: &str) -> Result<model_store::Model, String> {
    model_store::Model::from_id(id).ok_or_else(|| {
        let ids: Vec<&str> = model_store::Model::ALL.iter().map(|m| m.id()).collect();
        format!("unknown model '{id}'; expected one of {}", ids.join(", "))
    })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    eprintln!("Preparing the {} speech model...", args.model.id());
    let mut last = u64::MAX;
    let model_path = model_store::ensure_available(args.model, &mut |done, total| {
        let pct = total.map(|t| done * 100 / t.max(1)).unwrap_or(0);
        if pct != last {
            last = pct;
            eprint!("\r  {pct}%");
        }
    })?;
    if last != u64::MAX {
        eprintln!("\r  done.");
    }

    eprintln!("Decoding {}...", args.file.display());
    let audio = decode::decode(&args.file)?;
    eprintln!("  {:.1} minutes of audio", audio.duration / 60.0);

    let threads = args.threads.unwrap_or_else(transcribe::default_threads);
    eprintln!("Transcribing with {threads} threads...");
    let opts = transcribe::Options {
        language: args.lang.clone(),
        threads,
        model_path,
        vad_model_path: model_store::vad_model_path()?,
        vocabulary: args.vocabulary.clone(),
    };

    let mut last_pct = -1;
    let transcript = transcribe::transcribe(
        &audio,
        &opts,
        &mut |p| {
            if p != last_pct {
                last_pct = p;
                eprint!("\r  {p}%");
            }
        },
        &|| false,
    )?;
    eprintln!("\r  done — {} segments", transcript.cues.len());

    let blocks = reflow::reflow(&transcript.cues);
    let title = args
        .file
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let meta = render::DocumentMeta {
        title,
        duration: audio.duration,
        model: args.model.id().to_string(),
        backend: transcript.backend.to_string(),
        vocabulary_used: opts
            .vocabulary
            .as_deref()
            .and_then(transcribe::vocabulary_prompt)
            .is_some(),
    };

    let docx_path = output::unique_path(&args.file.with_extension("docx"));
    std::fs::write(&docx_path, render::docx::render_docx(&blocks, &meta)?)?;

    let font_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/fonts");
    let pdf_path = output::unique_path(&args.file.with_extension("pdf"));
    std::fs::write(
        &pdf_path,
        render::pdf::render_pdf(&blocks, &meta, &font_dir)?,
    )?;

    eprintln!("Wrote {}", docx_path.display());
    eprintln!("Wrote {}", pdf_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocabulary_flag_is_optional_and_passed_through() {
        let args = Args::try_parse_from(["transcriba", "x.mp3"]).unwrap();
        assert_eq!(args.vocabulary, None);

        let args =
            Args::try_parse_from(["transcriba", "x.mp3", "--vocabulary", "Contoso, SLA"]).unwrap();
        assert_eq!(args.vocabulary.as_deref(), Some("Contoso, SLA"));
    }

    #[test]
    fn model_flag_defaults_to_large_v3_turbo_and_accepts_any_table_id() {
        let args = Args::try_parse_from(["transcriba", "x.mp3"]).unwrap();
        assert_eq!(args.model, model_store::Model::LargeV3Turbo);

        let args = Args::try_parse_from(["transcriba", "x.mp3", "--model", "small"]).unwrap();
        assert_eq!(args.model, model_store::Model::Small);

        assert!(Args::try_parse_from(["transcriba", "x.mp3", "--model", "huge"]).is_err());
    }
}
