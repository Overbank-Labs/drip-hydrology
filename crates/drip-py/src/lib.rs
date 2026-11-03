use pyo3::prelude::*;

#[pymodule]
fn _drip(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
