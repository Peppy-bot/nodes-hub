//! The zones of a saved map, as room_map:v1 states them: each zone parsed from its request
//! or from the map's zones file, its name by the rule of a map name, its outline 3 points or
//! more, each finite, inside the map's closed extent, and a speed zone's speed above 0; and
//! the changes add_zones and remove_zones make to a map's zones, in their order, as Nav2's
//! vector object server's AddShapes and RemoveShapes change its shapes
//! (nav2_map_server src/vo_server/vector_object_server.cpp:379-569).

use control_core::positive_finite::PositiveFinite;
use mapping_core::{MapName, SavedZone, SavedZoneKind};
use navigation_core::saved_grid::MapExtent;
use navigation_core::zones::{Zone, ZoneKind, ZonePolygon};

/// How far (m) a point's z may lie from 0, as room_map's add_zones takes it.
const FLAT_Z_M: f64 = 1e-9;

/// A zone of add_zones' request: its place in its list, its name, its outline's frame and
/// points, and its kind with its speed as the request gives them.
#[derive(Clone, Debug)]
pub struct RequestedZone {
    pub index: usize,
    pub name: String,
    pub frame: String,
    pub points: Vec<[f64; 3]>,
    pub kind: RequestedKind,
}

/// A requested zone's kind: a keepout zone, or a speed zone with its max_speed_m_s.
#[derive(Clone, Copy, Debug)]
pub enum RequestedKind {
    Keepout,
    Speed { max_speed_m_s: f64 },
}

impl RequestedZone {
    /// The zone's list and its place in it, as add_zones' message names a refused zone.
    pub fn place(&self) -> String {
        let list = match self.kind {
            RequestedKind::Keepout => "keepout_zones",
            RequestedKind::Speed { .. } => "speed_zones",
        };
        format!("{list}[{}]", self.index)
    }
}

/// The zone of `requested`, on a map of `extent`; or why the zone is refused, with what to
/// send. Its outline's frame is checked by the call before any zone is taken.
pub fn parse_requested(requested: &RequestedZone, extent: &MapExtent) -> Result<Zone, String> {
    let kind = match requested.kind {
        RequestedKind::Keepout => SavedZoneKind::Keepout,
        RequestedKind::Speed { max_speed_m_s } => SavedZoneKind::Speed { max_speed_m_s },
    };
    parse_zone(&requested.name, &requested.points, kind, extent)
}

/// The zone of `saved`, which the map of `extent` holds in its zones file; or why it does
/// not read.
pub fn parse_saved(saved: &SavedZone, extent: &MapExtent) -> Result<Zone, String> {
    let points: Vec<[f64; 3]> = saved.polygon.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    parse_zone(&saved.name, &points, saved.kind, extent)
}

/// The zone of `name`, `points` and `kind` on a map of `extent`, checked in this order: its
/// name, its outline's points and their x and y, each point's z, each point inside the map,
/// then its speed.
fn parse_zone(
    name: &str,
    points: &[[f64; 3]],
    kind: SavedZoneKind,
    extent: &MapExtent,
) -> Result<Zone, String> {
    MapName::parse(name)
        .map_err(|e| format!("a zone's name follows the rule of a map name: {e}"))?;
    let flat: Vec<[f64; 2]> = points.iter().map(|&[x, y, _]| [x, y]).collect();
    let polygon = ZonePolygon::parse(&flat).map_err(|e| e.to_string())?;
    if let Some(point) = points
        .iter()
        .find(|point| point[2].is_nan() || point[2].abs() > FLAT_Z_M)
    {
        return Err(format!(
            "the point {point:?} lies off the floor or is not finite: give each point a z of 0"
        ));
    }
    if let Some(point) = flat.iter().find(|&&point| !extent.contains(point)) {
        return Err(format!(
            "the point {point:?} lies outside the map, whose extent [x_min, x_max, y_min, y_max] \
             is {:?}: give points inside it, as get_map_state gives it",
            [
                extent.min()[0],
                extent.max()[0],
                extent.min()[1],
                extent.max()[1]
            ]
        ));
    }
    let kind = match kind {
        SavedZoneKind::Keepout => ZoneKind::Keepout,
        SavedZoneKind::Speed { max_speed_m_s } => ZoneKind::Speed {
            max_speed_m_s: PositiveFinite::parse(max_speed_m_s).map_err(|_| {
                format!(
                    "max_speed_m_s {max_speed_m_s} is no speed: give a finite speed above 0 \
                     (m/s)"
                )
            })?,
        },
    };
    Ok(Zone {
        name: name.to_owned(),
        kind,
        polygon,
    })
}

/// `zone` as the map's zones file holds it.
pub fn saved_of(zone: &Zone) -> SavedZone {
    SavedZone {
        name: zone.name.clone(),
        kind: match zone.kind {
            ZoneKind::Keepout => SavedZoneKind::Keepout,
            ZoneKind::Speed { max_speed_m_s } => SavedZoneKind::Speed {
                max_speed_m_s: max_speed_m_s.get(),
            },
        },
        polygon: zone.polygon.points().to_vec(),
    }
}

/// What an add_zones does to a map's zones: the zones after it, how many requested zones
/// it took, and each one it refused with why, named by its list and its place in it.
#[derive(Debug)]
pub struct Added {
    pub zones: Vec<Zone>,
    pub taken: usize,
    pub refused: Vec<String>,
}

/// AddShapes over `zones`, on a map of `extent`: `requested` taken one at a time in their
/// order, each refused zone left out, a name the zones hold replacing its zone of either
/// kind in its place, and a new name after the zones.
pub fn add(zones: Vec<Zone>, requested: &[RequestedZone], extent: &MapExtent) -> Added {
    let mut added = Added {
        zones,
        taken: 0,
        refused: Vec::new(),
    };
    for request in requested {
        let zone = match parse_requested(request, extent) {
            Ok(zone) => zone,
            Err(why) => {
                added
                    .refused
                    .push(format!("{} {:?}: {why}", request.place(), request.name));
                continue;
            }
        };
        match added.zones.iter().position(|held| held.name == zone.name) {
            Some(place) => added.zones[place] = zone,
            None => added.zones.push(zone),
        }
        added.taken += 1;
    }
    added
}

/// What a remove_zones does to a map's zones: the zones after it, how many it removed, and
/// each name it found no zone of.
#[derive(Debug)]
pub struct Removed {
    pub zones: Vec<Zone>,
    pub removed: usize,
    pub missing: Vec<String>,
}

/// RemoveShapes over `zones`: each of `names` in their order removes its zone, and a name
/// whose zone is not held then, one given twice among them, is missing.
pub fn remove(zones: Vec<Zone>, names: &[String]) -> Removed {
    names.iter().fold(
        Removed {
            zones,
            removed: 0,
            missing: Vec::new(),
        },
        |mut removed, name| {
            match removed.zones.iter().position(|zone| zone.name == *name) {
                Some(place) => {
                    removed.zones.remove(place);
                    removed.removed += 1;
                }
                None => removed.missing.push(name.clone()),
            }
            removed
        },
    )
}
