//! The camera controls of the node: what a service asks of one, and how a
//! V4L2 device holds it.

use camera_core::controls::{
    AutoManualControl, AutoManualSetting, ControlDevice, ControlFailure, set_level,
};
use camera_core::v4l2::{
    CID_AUTO_WHITE_BALANCE, CID_BRIGHTNESS, CID_CONTRAST, CID_EXPOSURE_ABSOLUTE, CID_EXPOSURE_AUTO,
    CID_GAIN, CID_WHITE_BALANCE_TEMPERATURE, EXPOSURE_AUTO, EXPOSURE_MANUAL,
};

/// A V4L2 control of the device, and what a failed write calls it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4lControl {
    pub cid: u32,
    pub name: &'static str,
}

impl V4lControl {
    const fn new(cid: u32, name: &'static str) -> Self {
        Self { cid, name }
    }
}

const BRIGHTNESS: V4lControl = V4lControl::new(CID_BRIGHTNESS, "brightness");
const CONTRAST: V4lControl = V4lControl::new(CID_CONTRAST, "contrast");
const GAIN: V4lControl = V4lControl::new(CID_GAIN, "gain");

/// Exposure, whose setpoint is the absolute exposure in 100 us units.
const EXPOSURE: AutoManualControl<V4lControl> = AutoManualControl {
    switch: V4lControl::new(CID_EXPOSURE_AUTO, "exposure mode"),
    auto: EXPOSURE_AUTO,
    manual: EXPOSURE_MANUAL,
    setpoint: V4lControl::new(CID_EXPOSURE_ABSOLUTE, "exposure value (the mode is manual)"),
    setpoint_follows_auto: false,
};

/// White balance, whose mode control is a boolean and whose setpoint is the
/// colour temperature.
const WHITE_BALANCE: AutoManualControl<V4lControl> = AutoManualControl {
    switch: V4lControl::new(CID_AUTO_WHITE_BALANCE, "white balance mode"),
    auto: 1,
    manual: 0,
    setpoint: V4lControl::new(
        CID_WHITE_BALANCE_TEMPERATURE,
        "white balance temperature (the mode is manual)",
    ),
    setpoint_follows_auto: false,
};

/// A camera control to apply
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CameraControlRequest {
    /// Set exposure: auto, or manual at an exposure in the device's unit
    SetExposure(AutoManualSetting),
    /// Set white balance: auto, or manual at a temperature in kelvin
    SetWhiteBalance(AutoManualSetting),
    /// Set gain level in camera-specific units
    SetGain { value: i32 },
    /// Set brightness level
    SetBrightness { value: i32 },
    /// Set contrast level
    SetContrast { value: i32 },
}

/// Result of applying a camera control: the value the driver kept
/// ([`camera_core::controls::VALUE_UNAVAILABLE`] in an auto mode or when the
/// driver gives no reading), or why the write gave none.
pub type ControlResult = Result<i32, ControlFailure>;

impl CameraControlRequest {
    /// Applies the request on `device`.
    pub(crate) fn apply(
        &self,
        device: &mut impl ControlDevice<Control = V4lControl>,
    ) -> ControlResult {
        match self {
            Self::SetExposure(setting) => EXPOSURE.set(device, *setting),
            Self::SetWhiteBalance(setting) => WHITE_BALANCE.set(device, *setting),
            Self::SetGain { value } => set_level(device, GAIN, *value),
            Self::SetBrightness { value } => set_level(device, BRIGHTNESS, *value),
            Self::SetContrast { value } => set_level(device, CONTRAST, *value),
        }
    }
}

#[cfg(test)]
mod tests {
    use camera_core::controls::VALUE_UNAVAILABLE;
    use camera_core_testing::FakeDevice;

    use super::*;

    /// The controls a played device took, by their ids, with their values.
    fn written(device: &FakeDevice<V4lControl>) -> Vec<(u32, i32)> {
        device
            .writes()
            .iter()
            .map(|(control, value)| (control.cid, *value))
            .collect()
    }

    #[test]
    fn each_level_writes_its_control_and_answers_the_value_the_driver_kept() {
        for (request, cid) in [
            (CameraControlRequest::SetGain { value: 123 }, CID_GAIN),
            (
                CameraControlRequest::SetBrightness { value: 123 },
                CID_BRIGHTNESS,
            ),
            (
                CameraControlRequest::SetContrast { value: 123 },
                CID_CONTRAST,
            ),
        ] {
            let mut device = FakeDevice::rounding_to(10);
            assert_eq!(request.apply(&mut device), Ok(120), "{request:?}");
            assert_eq!(written(&device), [(cid, 123)]);

            let mut unread = FakeDevice::rounding_to(10).without_readings();
            assert_eq!(request.apply(&mut unread), Ok(VALUE_UNAVAILABLE));
        }
    }

    #[test]
    fn manual_modes_switch_first_and_answer_the_setpoint_the_driver_kept() {
        for (request, writes) in [
            (
                CameraControlRequest::SetExposure(AutoManualSetting::Manual(123)),
                [(CID_EXPOSURE_AUTO, 1), (CID_EXPOSURE_ABSOLUTE, 123)],
            ),
            (
                CameraControlRequest::SetWhiteBalance(AutoManualSetting::Manual(123)),
                [
                    (CID_AUTO_WHITE_BALANCE, 0),
                    (CID_WHITE_BALANCE_TEMPERATURE, 123),
                ],
            ),
        ] {
            let mut device = FakeDevice::rounding_to(10);
            assert_eq!(request.apply(&mut device), Ok(120), "{request:?}");
            assert_eq!(written(&device), writes);
        }
    }

    #[test]
    fn auto_modes_write_their_switch_alone_and_answer_minus_one() {
        for (request, write, setpoint) in [
            (
                CameraControlRequest::SetExposure(AutoManualSetting::Auto),
                (CID_EXPOSURE_AUTO, 0),
                EXPOSURE.setpoint,
            ),
            (
                CameraControlRequest::SetWhiteBalance(AutoManualSetting::Auto),
                (CID_AUTO_WHITE_BALANCE, 1),
                WHITE_BALANCE.setpoint,
            ),
        ] {
            let mut device = FakeDevice::rounding_to(1).holding(setpoint, 120);
            assert_eq!(
                request.apply(&mut device),
                Ok(VALUE_UNAVAILABLE),
                "{request:?}"
            );
            assert_eq!(written(&device), [write]);
        }
    }
}
