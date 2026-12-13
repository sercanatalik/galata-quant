//! **Hour-of-day seasonal factors**: intraday volatility's daily cycle,
//! taken out of the returns before a model is fitted and put back into the
//! forecast (`port-fitted-covariance-to-rust`, design D1).
//!
//! galata-research's `gr.timeseries.seasonal_factors(by="hour_of_day",
//! stat="mean_abs")` and `deseasonalize`, held at 1e-12:
//!
//! - a return belongs to the weekday (Monday = 1) and UTC hour of its bar's
//!   open; the cells are those the instrument's returns occupy;
//! - a cell's raw scale is the mean |return| of its *hour*, over every
//!   weekday, from the returns inside the fit window (opened at or after its
//!   start, closed by its end);
//! - the factor is that scale over the root mean square of the scales of the
//!   instrument's cells, so the average variance is kept;
//! - an occupied hour with no return in the window has no factor, and is
//!   refused;
//! - a forecast for a bar is multiplied back by the factor of the bar's own
//!   cell, so nothing after the fit is read.

use std::collections::BTreeMap;

use crate::Refused;

const HOUR_US: i64 = 3_600_000_000;
const DAY_US: i64 = 86_400_000_000;

/// One return of one instrument: its bar's open and close (µs since the
/// epoch, UTC) and its value.
#[derive(Debug, Clone, Copy)]
pub struct Obs {
    /// The instrument, as an index into the names given alongside.
    pub ticker: usize,
    /// The bar's open.
    pub ts: i64,
    /// The bar's close.
    pub close_ts: i64,
    /// The return.
    pub value: f64,
}

/// The weekday (Monday = 1 … Sunday = 7) and UTC hour of an instant.
pub fn cell(ts: i64) -> (u8, u8) {
    let days = ts.div_euclid(DAY_US);
    let weekday = ((days + 3).rem_euclid(7) + 1) as u8; // 1970-01-01 was a Thursday
    let hour = (ts.rem_euclid(DAY_US) / HOUR_US) as u8;
    (weekday, hour)
}

/// One cell's factor and the count of returns fitted in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Factor {
    /// The returns of the cell inside the fit window.
    pub n: usize,
    /// The factor.
    pub factor: f64,
}

/// Every instrument's factors, by (instrument, weekday, hour).
#[derive(Debug, Clone)]
pub struct Factors {
    /// The table.
    pub cells: BTreeMap<(usize, u8, u8), Factor>,
    /// The fit window's end (µs).
    pub fit_end: i64,
}

fn mean(values: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in values {
        s += v;
    }
    s / values.len() as f64
}

/// Hour-of-day factors from `obs`, fitted over `[fit_start, fit_end]`.
/// `names` are the instruments' names, for the refusal's words.
pub fn hour_of_day(
    obs: &[Obs],
    names: &[String],
    fit_start: i64,
    fit_end: i64,
) -> Result<Factors, Refused> {
    let mut occupied: BTreeMap<usize, Vec<(u8, u8)>> = BTreeMap::new();
    let mut by_hour: BTreeMap<(usize, u8), Vec<f64>> = BTreeMap::new();
    let mut counts: BTreeMap<(usize, u8, u8), usize> = BTreeMap::new();
    for o in obs {
        let (w, h) = cell(o.ts);
        let cells = occupied.entry(o.ticker).or_default();
        if !cells.contains(&(w, h)) {
            cells.push((w, h));
        }
        if o.ts >= fit_start && o.close_ts <= fit_end {
            by_hour
                .entry((o.ticker, h))
                .or_default()
                .push(o.value.abs());
            *counts.entry((o.ticker, w, h)).or_default() += 1;
        }
    }
    let mut empty: Vec<(String, u8, u8)> = Vec::new();
    let mut raw: BTreeMap<(usize, u8, u8), f64> = BTreeMap::new();
    for (&ticker, cells) in &occupied {
        for &(w, h) in cells {
            match by_hour.get(&(ticker, h)).map(|v| mean(v)) {
                Some(s) if s > 0.0 => {
                    raw.insert((ticker, w, h), s);
                }
                _ => empty.push((names[ticker].clone(), w, h)),
            }
        }
    }
    if !empty.is_empty() {
        empty.sort();
        let named: Vec<String> = empty
            .iter()
            .take(5)
            .map(|(t, w, h)| format!("{t} weekday {w} hour {h}"))
            .collect();
        return Err(Refused::new(format!(
            "no return in the fit window to estimate {} cell(s) from: {}",
            empty.len(),
            named.join(", ")
        )));
    }
    let mut cells = BTreeMap::new();
    for &ticker in occupied.keys() {
        let mine: Vec<((usize, u8, u8), f64)> = raw
            .range((ticker, 0, 0)..=(ticker, u8::MAX, u8::MAX))
            .map(|(k, v)| (*k, *v))
            .collect();
        let squares: Vec<f64> = mine.iter().map(|(_, s)| s * s).collect();
        let rms = mean(&squares).sqrt();
        for (key, s) in mine {
            cells.insert(
                key,
                Factor {
                    n: counts.get(&key).copied().unwrap_or(0),
                    factor: s / rms,
                },
            );
        }
    }
    Ok(Factors { cells, fit_end })
}

fn instant(us: i64) -> String {
    let days = us.div_euclid(DAY_US);
    let secs = us.rem_euclid(DAY_US) / 1_000_000;
    // Civil date from days since the epoch (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}+00:00",
        secs / 3600,
        (secs / 60) % 60,
        secs % 60
    )
}

impl Factors {
    /// The factor of `ticker`'s cell at instant `ts`, if the table holds it.
    pub fn at(&self, ticker: usize, ts: i64) -> Option<f64> {
        let (w, h) = cell(ts);
        self.cells.get(&(ticker, w, h)).map(|f| f.factor)
    }

    /// Each return over its cell's factor. A return in a cell the table does
    /// not hold is refused, in research's words.
    pub fn deseasonalise(&self, obs: &[Obs], names: &[String]) -> Result<Vec<f64>, Refused> {
        let mut out = Vec::with_capacity(obs.len());
        let mut missing: Vec<&Obs> = Vec::new();
        for o in obs {
            match self.at(o.ticker, o.ts) {
                Some(f) => out.push(o.value / f),
                None => missing.push(o),
            }
        }
        if let Some(first) = missing.first() {
            return Err(Refused::new(format!(
                "no factor for {} row(s), first {} at {}; fit factors on these tickers and cells",
                missing.len(),
                names[first.ticker],
                instant(first.ts)
            )));
        }
        Ok(out)
    }

    /// The factor a forecast for the bar opening at `ts` is multiplied by:
    /// √(factor²), as research's walk takes it.
    pub fn target(&self, ticker: usize, ts: i64) -> Result<f64, Refused> {
        match self.at(ticker, ts) {
            Some(f) => Ok((f * f).sqrt()),
            None => Err(Refused::new(
                "no factor for 1 target bar(s) at h=1; fit factors on every cell the bars occupy",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_monday_and_its_hours() {
        // 2026-03-02 was a Monday.
        let monday = 1_772_409_600_000_000;
        assert_eq!(cell(monday), (1, 0));
        assert_eq!(cell(monday + 22 * HOUR_US), (1, 22));
        assert_eq!(cell(monday + 6 * DAY_US), (7, 0));
        assert_eq!(instant(monday + 22 * HOUR_US), "2026-03-02 22:00:00+00:00");
    }
}
