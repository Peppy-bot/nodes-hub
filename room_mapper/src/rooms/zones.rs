//! The zones of a saved map, as room_map:v1 states them: each zone of an add_zones request
//! parsed into navigation_core's [`Zone`], its name by the rule of a map name, its outline 3
//! points or more, each finite with a z of 0, and a speed zone's speed above 0; each zone of
//! a request or of the map's zones file inside the map's closed extent; and the changes
//! add_zones and remove_zones make to a map's zones, in their order, as Nav2's vector object
//! server's AddShapes and RemoveShapes change its shapes
//! (nav2_map_server src/vo_server/vector_object_server.cpp:379-569).

use mapping_core::MapName;
use navigation_core::saved_grid::MapExtent;
use navigation_core::zones::{NotAZoneSpeed, Zone, ZoneKind, ZonePolygon};

/// How far (m) a point's z may lie from 0, as room_map's add_zones takes it.
const FLAT_Z_M: f64 = 1e-9;

/// A zone of add_zones' request: its list and its place in it, as `speed_zones[1]`, the
/// frame of its outline, and the zone, or why it is refused, named by its place and name.
#[derive(Clone, Debug)]
pub struct RequestedZone {
    pub place: String,
    pub frame: String,
    pub zone: Result<Zone, String>,
}

impl RequestedZone {
    /// The zone at `index` of the request's list `list`, of `name`, an outline of `points` in
    /// `frame`, and `kind`: checked in this order, its name, its outline's points and their
    /// x and y, each point's z, then its speed. Its outline's frame is checked by the call
    /// before any zone is taken, and its points against the map by [`add`].
    pub fn parse(
        list: &str,
        index: usize,
        name: String,
        frame: String,
        points: &[[f64; 3]],
        kind: Result<ZoneKind, NotAZoneSpeed>,
    ) -> Self {
        let place = format!("{list}[{index}]");
        let zone =
            zone_of(name.clone(), points, kind).map_err(|why| format!("{place} {name:?}: {why}"));
        Self { place, frame, zone }
    }
}

fn zone_of(
    name: String,
    points: &[[f64; 3]],
    kind: Result<ZoneKind, NotAZoneSpeed>,
) -> Result<Zone, String> {
    MapName::parse(&name)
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
    Ok(Zone {
        name,
        kind: kind.map_err(|e| e.to_string())?,
        polygon,
    })
}

/// Refuses `zone` when a point of its outline lies outside the map of `extent`, with what to
/// send.
pub fn refuse_outside(zone: &Zone, extent: &MapExtent) -> Result<(), String> {
    let Some(point) = zone
        .polygon
        .points()
        .iter()
        .find(|&&point| !extent.contains(point))
    else {
        return Ok(());
    };
    Err(format!(
        "the point {point:?} lies outside the map, whose extent [x_min, x_max, y_min, y_max] \
         is {:?}: give points inside it, as get_map_state gives it",
        [
            extent.min()[0],
            extent.max()[0],
            extent.min()[1],
            extent.max()[1]
        ]
    ))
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
        let zone = request.zone.clone().and_then(|zone| {
            refuse_outside(&zone, extent)
                .map_err(|why| format!("{} {:?}: {why}", request.place, zone.name))
                .map(|()| zone)
        });
        let zone = match zone {
            Ok(zone) => zone,
            Err(refused) => {
                added.refused.push(refused);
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
