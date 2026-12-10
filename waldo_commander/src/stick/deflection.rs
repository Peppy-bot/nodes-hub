//! How far an operator's controls are pushed, as a target of drive_targets
//! gives it.

/// The controls of a target, each axis a fraction of full deflection from
/// -1 to 1: `x` forward (+) and back, `y` leftward (+) and rightward,
/// `turn` counterclockwise (+) and clockwise, seen from above. A control
/// rests exactly where its axis is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deflection {
    x: f64,
    y: f64,
    turn: f64,
}

impl Deflection {
    /// The deflection a target gives, each axis finite and from -1 to 1.
    pub fn parse(x: f64, y: f64, turn: f64) -> Result<Self, String> {
        for (name, value) in [("x", x), ("y", y), ("turn", turn)] {
            if !(-1.0..=1.0).contains(&value) {
                return Err(format!(
                    "a deflection {name} of {value} lies outside -1 to 1: send each of x, y and \
                     turn as a fraction of full deflection from -1 to 1"
                ));
            }
        }
        Ok(Self { x, y, turn })
    }

    pub fn x(self) -> f64 {
        self.x
    }

    pub fn y(self) -> f64 {
        self.y
    }

    pub fn turn(self) -> f64 {
        self.turn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deflection_holds_each_axis_from_minus_one_to_one() {
        let full = Deflection::parse(1.0, -1.0, 0.5).unwrap();
        assert_eq!([full.x(), full.y(), full.turn()], [1.0, -1.0, 0.5]);
        let rest = Deflection::parse(0.0, -0.0, 0.0).unwrap();
        assert_eq!([rest.x(), rest.y(), rest.turn()], [0.0; 3]);
        assert_ne!(full, rest);
        assert_eq!(
            Deflection::parse(0.0, 1.5, 0.0).unwrap_err(),
            "a deflection y of 1.5 lies outside -1 to 1: send each of x, y and turn as a \
             fraction of full deflection from -1 to 1"
        );
        for bad in [f64::NAN, f64::INFINITY, -1.0 - f64::EPSILON] {
            assert!(Deflection::parse(0.0, 0.0, bad).is_err(), "{bad}");
        }
    }
}
