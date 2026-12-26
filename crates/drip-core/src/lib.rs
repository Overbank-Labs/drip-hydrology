// Copyright 2026 Overbank Labs LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

pub mod config;
#[cfg(feature = "diff")]
pub mod diff;
pub mod engine;
pub mod network;
pub mod parallel;
pub mod physics;
pub mod schema;
pub mod types;

pub use config::*;
pub use engine::{DripModel, ForcingView, MassBalanceReport, SimulationOutput, StepOutput, SCHEMA_VERSION};
pub use network::ReachNetwork;
pub use parallel::{available_threads, get_num_threads, set_num_threads, with_thread_pool};
pub use schema::{
    export_catalog_json, get_model_catalog, is_vector_param_name, valid_hru_param_names,
    validate_params, ModelCatalog, ParameterMeta,
};
pub use types::*;
