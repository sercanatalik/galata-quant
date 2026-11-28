//! **The joint sample**: the rows at which every instrument has a return.
//!
//! galata-research's `gr.models.corr.joint`, which a covariance is computed
//! over: long returns (`ticker, ts, close_ts, value`) pivoted to one column
//! per instrument and kept only where every instrument has a value. A row
//! that follows a removed row is marked `after_gap`, the first kept row
//! never is, and the instrument whose first return starts the sample is
//! named, since it is the one a too-short sample is short because of.
//!
//! A missing value is `None`. A NaN is a value, as it is in polars, which
//! research's version runs on.

use std::collections::{BTreeMap, BTreeSet};

use crate::Refused;

/// The joint sample, row-major: `values[row * tickers.len() + column]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Joint {
    /// The instruments, sorted; a column per instrument, in this order.
    pub tickers: Vec<String>,
    /// Each kept row's bar opening, in the caller's unit, ascending.
    pub ts: Vec<i64>,
    /// Each kept row's bar close.
    pub close_ts: Vec<i64>,
    /// Whether a row followed a row that was not kept. False for the first.
    pub after_gap: Vec<bool>,
    /// The returns, row-major.
    pub values: Vec<f64>,
    /// The instrument whose first return starts the sample.
    pub youngest: String,
}

impl Joint {
    /// How many rows.
    pub fn rows(&self) -> usize {
        self.ts.len()
    }

    /// How many instruments.
    pub fn width(&self) -> usize {
        self.tickers.len()
    }

    /// One row's returns.
    pub fn row(&self, r: usize) -> &[f64] {
        let n = self.width();
        &self.values[r * n..(r + 1) * n]
    }
}

/// The joint sample of long returns: one entry per (ticker, ts, close_ts).
///
/// Refused with fewer than two instruments, with columns of different
/// lengths, or with two values for one instrument at one bar (research's
/// pivot refuses that too).
pub fn joint(
    ticker: &[String],
    ts: &[i64],
    close_ts: &[i64],
    value: &[Option<f64>],
) -> Result<Joint, Refused> {
    let len = ticker.len();
    if ts.len() != len || close_ts.len() != len || value.len() != len {
        return Err(Refused::new(format!(
            "the returns' columns differ in length: {len} tickers, {} ts, {} close_ts, {} values",
            ts.len(),
            close_ts.len(),
            value.len()
        )));
    }
    let tickers: Vec<String> = ticker
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if tickers.len() < 2 {
        return Err(Refused::new(format!(
            "a correlation needs two tickers or more; these returns hold {}",
            if tickers.is_empty() {
                "none".to_string()
            } else {
                tickers.join(", ")
            }
        )));
    }
    let column: BTreeMap<&str, usize> = tickers
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i))
        .collect();
    let n = tickers.len();

    // The pivot: one row per (ts, close_ts) that any instrument has, in time
    // order; a cell no entry fills, or one whose value is None, is missing.
    let mut grid: BTreeMap<(i64, i64), Vec<Option<f64>>> = BTreeMap::new();
    let mut seen: BTreeSet<(usize, i64, i64)> = BTreeSet::new();
    // The first ts at which each instrument has a value.
    let mut first: Vec<Option<i64>> = vec![None; n];
    for k in 0..len {
        let c = column[ticker[k].as_str()];
        if !seen.insert((c, ts[k], close_ts[k])) {
            return Err(Refused::new(format!(
                "the returns hold more than one value for {} at {}",
                ticker[k], ts[k]
            )));
        }
        grid.entry((ts[k], close_ts[k]))
            .or_insert_with(|| vec![None; n])[c] = value[k];
        if value[k].is_some() {
            first[c] = Some(first[c].map_or(ts[k], |f| f.min(ts[k])));
        }
    }

    // Research's choice: of the instruments' first returns sorted by (ts,
    // ticker), the last; or, when one instrument has none, the first such in
    // ticker order.
    let youngest = match first.iter().position(Option::is_none) {
        Some(c) => tickers[c].clone(),
        None => {
            let mut firsts: Vec<(i64, &str)> = first
                .iter()
                .zip(&tickers)
                .map(|(f, t)| (f.unwrap_or(i64::MIN), t.as_str()))
                .collect();
            firsts.sort();
            firsts
                .last()
                .map(|(_, t)| t.to_string())
                .unwrap_or_default()
        }
    };

    let mut out = Joint {
        tickers,
        ts: Vec::new(),
        close_ts: Vec::new(),
        after_gap: Vec::new(),
        values: Vec::new(),
        youngest,
    };
    let mut previous_present = true;
    for ((t, c), cells) in grid {
        let present = cells.iter().all(Option::is_some);
        if present {
            out.after_gap.push(!out.ts.is_empty() && !previous_present);
            out.ts.push(t);
            out.close_ts.push(c);
            out.values
                .extend(cells.iter().map(|v| v.unwrap_or(f64::NAN)));
        }
        previous_present = present;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long(
        rows: &[(&str, i64, Option<f64>)],
    ) -> (Vec<String>, Vec<i64>, Vec<i64>, Vec<Option<f64>>) {
        (
            rows.iter().map(|r| r.0.to_string()).collect(),
            rows.iter().map(|r| r.1).collect(),
            rows.iter().map(|r| r.1 + 1).collect(),
            rows.iter().map(|r| r.2).collect(),
        )
    }

    #[test]
    fn an_instrument_added_later_starts_the_sample_and_is_named() {
        // BTC from 9, NVDA from 10, both to 12 (the spec's scenario, in hours).
        let mut rows = Vec::new();
        for h in 9..=12 {
            rows.push(("BTC", h, Some(h as f64)));
        }
        for h in 10..=12 {
            rows.push(("NVDA", h, Some(-(h as f64))));
        }
        let (t, ts, c, v) = long(&rows);
        let j = joint(&t, &ts, &c, &v).unwrap();
        assert_eq!(j.ts, vec![10, 11, 12]);
        assert_eq!(j.youngest, "NVDA");
        assert_eq!(j.tickers, vec!["BTC", "NVDA"]);
        assert_eq!(j.row(0), &[10.0, -10.0]);
        // The first kept row is never after a gap, though 9 was removed.
        assert_eq!(j.after_gap, vec![false, false, false]);
    }

    #[test]
    fn a_row_after_a_removed_row_is_after_a_gap() {
        let rows = [
            ("A", 1, Some(1.0)),
            ("B", 1, Some(1.0)),
            ("A", 2, Some(1.0)),
            ("B", 2, None),
            ("A", 3, Some(1.0)),
            ("B", 3, Some(1.0)),
        ];
        let (t, ts, c, v) = long(&rows);
        let j = joint(&t, &ts, &c, &v).unwrap();
        assert_eq!(j.ts, vec![1, 3]);
        assert_eq!(j.after_gap, vec![false, true]);
    }

    #[test]
    fn one_instrument_is_refused() {
        let (t, ts, c, v) = long(&[("BTC", 1, Some(1.0))]);
        let e = joint(&t, &ts, &c, &v).unwrap_err();
        assert_eq!(
            e.reason,
            "a correlation needs two tickers or more; these returns hold BTC"
        );
    }

    #[test]
    fn an_instrument_with_no_value_is_the_youngest() {
        let (t, ts, c, v) = long(&[("A", 1, Some(1.0)), ("B", 1, None), ("C", 1, None)]);
        let j = joint(&t, &ts, &c, &v).unwrap();
        assert_eq!(j.youngest, "B");
        assert_eq!(j.rows(), 0);
    }

    #[test]
    fn two_values_for_one_bar_are_refused() {
        let (t, ts, c, v) = long(&[
            ("A", 1, Some(1.0)),
            ("A", 1, Some(2.0)),
            ("B", 1, Some(1.0)),
        ]);
        assert!(
            joint(&t, &ts, &c, &v)
                .unwrap_err()
                .reason
                .contains("more than one value for A")
        );
    }
}
