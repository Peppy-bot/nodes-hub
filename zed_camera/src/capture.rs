//! ZED USB capture over the `v4l` crate: side-by-side YUYV mmap streaming
//! plus standard V4L2 controls, in safe Rust. The unit serial comes from the
//! USB descriptor of the ZED's HID sibling ([`zed_serial`]); the video
//! interface carries none. The device runs auto exposure.

use std::io::{self, ErrorKind};
use std::path::Path;
use std::time::Duration;

use v4l::buffer::{Flags, Metadata, Type};
use v4l::control::{Control, Value};
use v4l::io::traits::CaptureStream;
use v4l::prelude::*;
use v4l::video::Capture as _;
use v4l::{Format, FourCC};

use camera_core::controls::{ControlDevice, ControlFailure};

use crate::resolution::{LegalFrameRate, Resolution};

/// Two buffers bound the queue: the newest completed frame is at most one
/// frame behind the sensor, with no drain logic.
const BUFFER_COUNT: u32 = 2;

const ZED_VENDOR_ID: &str = "2b03";
/// The ZED's HID (IMU) interface; its USB descriptor carries the unit serial.
const ZED_HID_PRODUCT_IDS: [&str; 3] = ["f681", "f781", "f881"];

/// The result of one grab attempt.
pub enum Grab {
    /// The frame's monotonic capture stamp, or the reason the frame was skipped.
    Frame {
        captured: Result<Duration, String>,
    },
    Timeout,
    Dead,
}

/// The monotonic clock's reading, the clock the buffers' flags name.
pub fn monotonic_now() -> Result<Duration, String> {
    nix::time::clock_gettime(nix::time::ClockId::CLOCK_MONOTONIC)
        .map(Duration::from)
        .map_err(|e| format!("the monotonic clock cannot be read: {e}"))
}

/// The buffer's capture stamp, which its flags say the driver took by the monotonic
/// clock at the start of the frame's exposure. uvcvideo flags every buffer so. Its stamp
/// is the host's clock when the driver decodes the frame's first packet, unless the
/// module runs with `hwtimestamps=1`, when it is the camera's presentation stamp, the
/// start of the frame's exposure, carried onto the host's clock. The module's
/// `clock=realtime` stamps by the realtime clock under the same flags.
fn capture_stamp(meta: &Metadata) -> Result<Duration, String> {
    if meta.flags.contains(Flags::ERROR) {
        return Err("the driver marked the frame corrupt. Check the USB connection".to_string());
    }
    if meta.flags & Flags::TIMESTAMP_MASK != Flags::TIMESTAMP_MONOTONIC
        || meta.flags & Flags::TSTAMP_SRC_MASK != Flags::TSTAMP_SRC_SOE
    {
        return Err(
            "use uvcvideo with clock=monotonic and start-of-exposure timestamps".to_string(),
        );
    }
    let (sec, usec) = (meta.timestamp.sec, meta.timestamp.usec);
    if sec < 0 || !(0..1_000_000).contains(&usec) || (sec, usec) == (0, 0) {
        return Err(format!(
            "invalid capture timestamp {sec} s and {usec} us. Check the uvcvideo driver"
        ));
    }
    Ok(Duration::from_secs(sec as u64) + Duration::from_micros(usec as u64))
}

fn copy_capture(
    frame: &[u8],
    meta: &Metadata,
    expected: usize,
    yuyv: &mut [u8],
) -> Result<Duration, String> {
    let captured = capture_stamp(meta)?;
    let received = (meta.bytesused as usize).min(frame.len());
    if received < expected {
        return Err(format!(
            "short stereo frame ({received} of {expected} bytes). Check the USB connection"
        ));
    }
    let destination = yuyv
        .get_mut(..expected)
        .ok_or_else(|| format!("provide at least {expected} bytes for a stereo frame"))?;
    destination.copy_from_slice(&frame[..expected]);
    Ok(captured)
}

/// Open ZED capture stream (V4L2 mmap streaming via `v4l`).
pub struct Capture {
    device: Device,
    stream: MmapStream<'static>,
    full_width: u32,
    height: u32,
}

impl Capture {
    /// Opens `/dev/video<dev_id>`, negotiates the side-by-side geometry at
    /// `fps`, resets every control to its driver default (so a restart never
    /// inherits the previous session), and starts streaming.
    pub fn open(
        dev_id: usize,
        resolution: Resolution,
        fps: LegalFrameRate,
    ) -> Result<Self, String> {
        let eye = resolution.eye_size();
        let (full_width, height) = (eye.width * 2, eye.height);

        let device = Device::new(dev_id).map_err(|e| format!("open /dev/video{dev_id}: {e}"))?;
        let yuyv = FourCC::new(b"YUYV");
        let format = device
            .set_format(&Format::new(full_width, height, yuyv))
            .map_err(|e| format!("set format: {e}"))?;
        if (format.width, format.height, format.fourcc) != (full_width, height, yuyv) {
            return Err(format!(
                "camera negotiated {}x{} {}, expected {full_width}x{height} YUYV",
                format.width, format.height, format.fourcc
            ));
        }
        device
            .set_params(&v4l::video::capture::Parameters::with_fps(u32::from(
                fps.per_second(),
            )))
            .map_err(|e| format!("set frame rate: {e}"))?;
        reset_controls_to_defaults(&device);

        let stream = MmapStream::with_buffers(&device, Type::VideoCapture, BUFFER_COUNT)
            .map_err(|e| format!("mmap stream: {e}"))?;
        Ok(Self {
            device,
            stream,
            full_width,
            height,
        })
    }

    /// Wait up to `timeout` for one side-by-side frame. A failed capture
    /// leaves `yuyv` untouched and names the failure in `Grab::Frame`.
    pub fn grab(&mut self, yuyv: &mut [u8], timeout: Duration) -> Grab {
        self.stream.set_timeout(timeout);
        let (frame, meta) = match self.stream.next() {
            Ok(next) => next,
            Err(e) if e.kind() == ErrorKind::TimedOut => return Grab::Timeout,
            Err(_) => return Grab::Dead,
        };
        let expected = (self.full_width * self.height * 2) as usize;
        Grab::Frame {
            captured: copy_capture(frame, meta, expected, yuyv),
        }
    }
}

/// The integer controls of the camera, by their V4L2 ids.
impl ControlDevice for Capture {
    type Control = u32;

    fn write(&mut self, cid: u32, value: i32) -> Result<(), ControlFailure> {
        self.device
            .set_control(Control {
                id: cid,
                value: Value::Integer(value as i64),
            })
            .map_err(|error| write_failure(cid, &error))
    }

    fn read(&self, cid: u32) -> Option<i32> {
        match self.device.control(cid).ok()?.value {
            Value::Integer(value) => Some(value as i32),
            Value::Boolean(value) => Some(i32::from(value)),
            _ => None,
        }
    }
}

/// The failure of a write of control `cid` that the driver refused with
/// `error`, of the kind its errno names.
fn write_failure(cid: u32, error: &io::Error) -> ControlFailure {
    ControlFailure::of_refused_write(error, format!("set control {cid:#x}: {error}"))
}

/// Best-effort sweep of every exposed control back to its driver default.
fn reset_controls_to_defaults(device: &Device) {
    let Ok(descriptions) = device.query_controls() else {
        return;
    };
    for control in descriptions {
        let _ = device.set_control(Control {
            id: control.id,
            value: Value::Integer(control.default),
        });
    }
}

/// V4L2 index from a /dev/video<N> path. Symlinks (udev-pinned names like
/// /dev/openarm/chest_cam) resolve to their target first.
pub fn device_index(device_path: &str) -> Result<usize, String> {
    let resolved = std::fs::canonicalize(device_path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| device_path.to_string());
    resolved
        .strip_prefix("/dev/video")
        .and_then(|index| index.parse().ok())
        .ok_or_else(|| format!("device_path must resolve to /dev/video<N>, got {device_path:?}"))
}

/// The unit serial that keys the factory calibration, read from the USB
/// descriptor of the ZED's HID interface.
pub fn zed_serial() -> Result<i32, String> {
    zed_serial_under(Path::new("/sys/bus/usb/devices"))
}

fn zed_serial_under(usb_devices: &Path) -> Result<i32, String> {
    let entries = std::fs::read_dir(usb_devices)
        .map_err(|e| format!("read {}: {e}", usb_devices.display()))?;
    let attr = |dir: &Path, name: &str| {
        std::fs::read_to_string(dir.join(name))
            .ok()
            .map(|s| s.trim().to_string())
    };
    let serials: Vec<String> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|dir| {
            attr(dir, "idVendor").as_deref() == Some(ZED_VENDOR_ID)
                && attr(dir, "idProduct").is_some_and(|p| ZED_HID_PRODUCT_IDS.contains(&p.as_str()))
        })
        .filter_map(|dir| attr(&dir, "serial"))
        .collect();
    match serials.as_slice() {
        [] => Err("no ZED HID interface on the USB bus; is the camera connected?".to_string()),
        [serial] => serial
            .parse()
            .map_err(|_| format!("ZED reported non-numeric serial {serial:?}")),
        many => Err(format!(
            "{} ZED units on the bus ({}); serial is ambiguous",
            many.len(),
            many.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use camera_core::v4l2::CID_CONTRAST;

    #[test]
    fn device_index_parses_only_video_paths() {
        assert_eq!(device_index("/dev/video7").unwrap(), 7);
        assert!(device_index("/dev/ttyUSB0").is_err());
    }

    #[test]
    fn a_failed_write_names_the_control() {
        let failure = write_failure(CID_CONTRAST, &io::Error::other("out of range"));
        assert!(failure.message.contains("0x980901"), "{}", failure.message);
    }

    /// The metadata of a buffer stamped 12.5 s by `flags`'s clock and instant.
    fn stamped(flags: Flags) -> Metadata {
        Metadata {
            bytesused: 0,
            flags,
            field: 0,
            timestamp: v4l::Timestamp::new(12, 500_000),
            sequence: 0,
        }
    }

    #[test]
    fn a_frame_carries_its_stamp_by_the_monotonic_clock_alone() {
        let start = Flags::TIMESTAMP_MONOTONIC | Flags::TSTAMP_SRC_SOE;
        let stamp = Ok(Duration::from_millis(12_500));
        assert_eq!(capture_stamp(&stamped(start)), stamp);
        assert_eq!(
            capture_stamp(&stamped(start | Flags::MAPPED | Flags::DONE)),
            stamp
        );
        let flagged_otherwise =
            Err("use uvcvideo with clock=monotonic and start-of-exposure timestamps".to_string());
        for flags in [
            Flags::TIMESTAMP_MONOTONIC | Flags::TSTAMP_SRC_EOF,
            Flags::TIMESTAMP_COPY | Flags::TSTAMP_SRC_SOE,
            Flags::TIMESTAMP_UNKNOWN | Flags::TSTAMP_SRC_SOE,
        ] {
            assert_eq!(
                capture_stamp(&stamped(flags)),
                flagged_otherwise,
                "{flags:?}"
            );
        }
        let early = Metadata {
            timestamp: v4l::Timestamp::new(-1, 500_000),
            ..stamped(start)
        };
        assert_eq!(
            capture_stamp(&early),
            Err(
                "invalid capture timestamp -1 s and 500000 us. Check the uvcvideo driver"
                    .to_string()
            )
        );
    }

    #[test]
    fn corrupt_buffers_and_invalid_timevals_give_no_capture_stamp() {
        let start = Flags::TIMESTAMP_MONOTONIC | Flags::TSTAMP_SRC_SOE;
        assert!(capture_stamp(&stamped(start | Flags::ERROR)).is_err());
        for (sec, usec) in [(0, 0), (1, 1_000_000)] {
            let meta = Metadata {
                timestamp: v4l::Timestamp::new(sec, usec),
                ..stamped(start)
            };
            assert!(capture_stamp(&meta).is_err(), "{sec}s {usec}us");
        }
    }

    #[test]
    fn a_short_transfer_reports_the_driver_error_or_byte_count_without_reusing_pixels() {
        let start = Flags::TIMESTAMP_MONOTONIC | Flags::TSTAMP_SRC_SOE;
        let pixels = [20, 128, 30, 128];
        let mut output = [0; 4];
        let mut receive = |flags, bytesused| {
            let meta = Metadata {
                bytesused,
                ..stamped(flags)
            };
            copy_capture(&pixels, &meta, pixels.len(), &mut output)
        };
        assert!(
            receive(start | Flags::ERROR, 0)
                .unwrap_err()
                .contains("corrupt")
        );
        assert!(receive(start, 2).unwrap_err().contains("2 of 4 bytes"));
        assert_eq!(output, [0; 4]);
        let meta = Metadata {
            bytesused: 4,
            ..stamped(start)
        };
        assert!(copy_capture(&pixels, &meta, pixels.len(), &mut output[..2]).is_err());
        assert_eq!(
            copy_capture(&pixels, &meta, pixels.len(), &mut output),
            Ok(Duration::from_millis(12_500))
        );
        assert_eq!(output, pixels);
    }

    #[test]
    fn capture_is_send() {
        // The node shares a Capture between its pipeline thread and service
        // handlers behind a mutex; losing Send must fail here, not in-container.
        fn assert_send<T: Send>() {}
        assert_send::<Capture>();
    }

    fn fake_usb_device(root: &Path, name: &str, vendor: &str, product: &str, serial: Option<&str>) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("idVendor"), format!("{vendor}\n")).unwrap();
        std::fs::write(dir.join("idProduct"), format!("{product}\n")).unwrap();
        if let Some(serial) = serial {
            std::fs::write(dir.join("serial"), format!("{serial}\n")).unwrap();
        }
    }

    #[test]
    fn serial_comes_from_the_zed_hid_descriptor() {
        let root = tempfile::tempdir().unwrap();
        fake_usb_device(root.path(), "1-1", "1d6b", "0002", Some("0000:00:14.0"));
        fake_usb_device(root.path(), "4-2.4.1", ZED_VENDOR_ID, "f682", None);
        fake_usb_device(
            root.path(),
            "1-2.3",
            ZED_VENDOR_ID,
            ZED_HID_PRODUCT_IDS[0],
            Some("10383163"),
        );
        assert_eq!(zed_serial_under(root.path()), Ok(10_383_163));
    }

    #[test]
    fn serial_reads_every_model_family_hid_id() {
        for (i, product) in ZED_HID_PRODUCT_IDS.iter().enumerate() {
            let root = tempfile::tempdir().unwrap();
            fake_usb_device(root.path(), "2-3", "2b03", product, Some("10383163"));
            fake_usb_device(root.path(), "2-4", "2b03", "f682", None);
            assert_eq!(zed_serial_under(root.path()), Ok(10_383_163), "id #{i}");
        }
    }

    #[test]
    fn serial_refuses_zero_or_many_units() {
        let root = tempfile::tempdir().unwrap();
        assert!(
            zed_serial_under(root.path())
                .unwrap_err()
                .contains("no ZED")
        );

        fake_usb_device(
            root.path(),
            "1-2",
            ZED_VENDOR_ID,
            ZED_HID_PRODUCT_IDS[0],
            Some("11111111"),
        );
        fake_usb_device(
            root.path(),
            "1-3",
            ZED_VENDOR_ID,
            ZED_HID_PRODUCT_IDS[0],
            Some("22222222"),
        );
        assert!(
            zed_serial_under(root.path())
                .unwrap_err()
                .contains("ambiguous")
        );
    }

    #[test]
    fn serial_refuses_non_numeric() {
        let root = tempfile::tempdir().unwrap();
        fake_usb_device(
            root.path(),
            "1-2",
            ZED_VENDOR_ID,
            ZED_HID_PRODUCT_IDS[0],
            Some("OV9782"),
        );
        assert!(
            zed_serial_under(root.path())
                .unwrap_err()
                .contains("non-numeric")
        );
    }
}
