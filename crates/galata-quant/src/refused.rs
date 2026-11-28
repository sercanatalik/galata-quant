/// A figure the inputs cannot support, with the reason: galata-research's
/// `Refused`, and the reason a calculator writes into a signal's `absent`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    /// Why, in words a reader of the record can act on.
    pub reason: String,
}

impl Refused {
    /// A refusal with this reason.
    pub fn new(reason: impl Into<String>) -> Refused {
        Refused {
            reason: reason.into(),
        }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for Refused {}
