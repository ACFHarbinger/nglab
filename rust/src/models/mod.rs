/*!
 * Pricing and risk models for financial derivatives.
 *
 * - `black_scholes`: closed-form Black-Scholes-Merton prices and Greeks.
 * - `credit_risk`: Merton-style structural credit model and CVA adjustment.
 * - `rough_bergomi`, `rough_heston`: rough-volatility Monte Carlo models.
 * - `inference`: bridge to the Python ML pipeline for training and
 *   prediction with learned models.
 */
pub mod black_scholes;
pub mod credit_risk;
pub mod inference;
pub mod rough_bergomi;
pub mod rough_heston;
