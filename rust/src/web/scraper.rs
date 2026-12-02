/*!
 * Generic traits for web scraping.
 */

use crate::errors::ArenaResult;

/**
 * Interface for components that scrape data from the web.
 *
 * Note: `async fn` in traits is generally discouraged in public interfaces
 * because it inhibits auto traits like `Send`. However, for internal usage
 * or where `Send` is not strictly required across thread bounds for the future itself,
 * we suppress this lint.
 */
#[allow(async_fn_in_trait)]
pub trait WebScraper {
    /**
     * Download data for selected targets and save to a CSV file.
     *
     * `output_path` is the file to create (or overwrite) with the CSV data.
     *
     * # Errors
     *
     * Returns an error if nothing is selected, a download fails, or the file
     * cannot be written.
     */
    async fn download_csv(&self, output_path: &str) -> ArenaResult<()>;
}
