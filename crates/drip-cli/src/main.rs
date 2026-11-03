use clap::{Parser, Subcommand};
use drip_core::*;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "drip")]
#[command(about = "Fast, modular, physically-based hydrology playground CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a hydrological simulation with the specified config and forcings
    Run {
        /// Path to model configuration TOML file
        #[arg(short, long)]
        config: Option<PathBuf>,

        /// Path to input weather forcings CSV file
        #[arg(short, long)]
        forcings: PathBuf,

        /// Path to output streamflow CSV file
        #[arg(short, long, default_value = "streamflow_output.csv")]
        output: PathBuf,

        /// Number of worker threads
        #[arg(short, long, default_value_t = 4)]
        threads: usize,
    },
    /// Print model physics catalog and parameter schema as JSON
    Schema,
    /// Generate a template TOML configuration file
    InitConfig {
        /// Path to write default config file
        #[arg(default_value = "drip_config.toml")]
        path: PathBuf,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Schema => {
            println!("{}", export_catalog_json());
        }
        Commands::InitConfig { path } => {
            let config = ModelConfig::default();
            let toml_str = toml::to_string_pretty(&config)?;
            let mut file = File::create(&path)?;
            file.write_all(toml_str.as_bytes())?;
            println!("Default configuration written to: {}", path.display());
        }
        Commands::Run {
            config,
            forcings,
            output,
            threads,
        } => {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global();

            let model_config: ModelConfig = if let Some(cfg_path) = config {
                let mut content = String::new();
                File::open(cfg_path)?.read_to_string(&mut content)?;
                toml::from_str(&content)?
            } else {
                ModelConfig::default()
            };

            // Read forcings CSV
            let mut rdr = csv::Reader::from_path(&forcings)?;
            let mut time_forcings = Vec::new();

            for result in rdr.deserialize() {
                let f: Forcing = result?;
                time_forcings.push(vec![f]);
            }

            println!(
                "Loaded {} forcing timesteps from {}",
                time_forcings.len(),
                forcings.display()
            );

            // Single basin setup
            let mut model = DripModel::lumped_default();
            model.config = model_config;

            println!("Running simulation with config: {:?}", model.config);
            let sim_output = model.run(&time_forcings);

            // Write output CSV
            let mut wtr = csv::Writer::from_path(&output)?;
            wtr.write_record(["timestep", "outlet_streamflow_m3_s", "mean_swe_mm", "mean_soil_moisture"])?;

            for (t, &q) in sim_output.outlet_flow_m3_s.iter().enumerate() {
                let swe = sim_output.mean_swe_mm.get(t).copied().unwrap_or(0.0);
                let sm = sim_output.mean_soil_moisture.get(t).copied().unwrap_or(0.0);
                wtr.write_record([
                    t.to_string(),
                    format!("{:.4}", q),
                    format!("{:.2}", swe),
                    format!("{:.4}", sm),
                ])?;
            }
            wtr.flush()?;

            println!(
                "Simulation complete. Output written to: {}\nCumulative mass balance error: {:.6} m³",
                output.display(),
                sim_output.cumulative_balance_error_m3
            );
        }
    }

    Ok(())
}
