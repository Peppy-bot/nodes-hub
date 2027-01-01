//! The planning scene's members on the wire: the requests of apply_collision_objects and
//! apply_attached_collision_object in the terms of motion_planning_core, whose
//! `PlanningScene` decides every rule of them, each object placed in the root of its frame's
//! chain, the robot frame's for an object that names no frame, at its timestamp and in the
//! robot frame at the latest time, and the scene as get_planning_scene answers it.

use std::time::SystemTime;

use chain_kinematics::nalgebra::Isometry3;
use control_core::geometry::{Point, Pose, Stamped};
use control_core::robot_tree::PlaceError;
use frame_tree::FrameName;
use frame_tree::UnitQuaternion;
use motion_planning_core::{AttachRequest, ObjectRequest, SceneSnapshot, ShapeFields};
use peppygen::exposed_services::motion_planning::get_planning_scene::{
    Response, ResponseAllowedPairsItem, ResponseAttachedObjectsItem,
    ResponseAttachedObjectsItemShapesItem, ResponseAttachedObjectsItemShapesItemMeshVerticesItem,
    ResponseObjectsItem, ResponseObjectsItemShapesItem,
    ResponseObjectsItemShapesItemMeshVerticesItem,
};
use peppygen::exposed_services::motion_planning::{
    apply_attached_collision_object, apply_collision_objects,
};

use crate::request::{RequestError, frame_or_robot, listed};

/// An entry of apply_collision_objects as its operation reads it: an add its pose and its
/// shapes, a move its pose, and a remove its id alone; each pose in the frame and at the
/// timestamp the entry gives.
pub enum ObjectRead {
    Add {
        id: String,
        pose: Stamped<Pose>,
        shapes: Vec<ShapeFields>,
    },
    Move {
        id: String,
        pose: Stamped<Pose>,
    },
    Remove {
        id: String,
    },
}

/// An entry of apply_collision_objects as the scene applies it, its object in the robot
/// frame, and, for an add or a move, where it places the object in the root of its frame's
/// chain, the frame that holds still across a move of the robot.
pub struct ObjectEntry {
    pub request: ObjectRequest,
    pub in_root: Option<Stamped<Pose>>,
}

/// What places an object's pose of apply_collision_objects, in the frame it names at its
/// timestamp: in the root of that frame's chain, stamped there at the latest time, and in the
/// robot frame; the planner's tree.
pub type ObjectPlacer<'p> =
    dyn Fn(&Stamped<Pose>) -> Result<(Stamped<Pose>, Pose), PlaceError> + 'p;

/// Why the robot's tree placed none of the objects that one placement places, of the planning
/// scene or of a request: their ids, and the failure of the placement.
#[derive(Debug)]
pub struct UnplacedObjects {
    pub ids: Vec<String>,
    pub error: Box<PlaceError>,
}

impl std::fmt::Display for UnplacedObjects {
    /// The objects by their ids, then the cause, as transform_lookup's message gives it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ids: Vec<String> = self.ids.iter().map(|id| format!("{id:?}")).collect();
        let objects = match ids.as_slice() {
            [_] => "the object",
            _ => "the objects",
        };
        write!(f, "{objects} {}: {}", listed(&ids, "and"), self.error)
    }
}

/// The entries of an apply_collision_objects request, in order, each as its operation reads
/// it, each pose in the frame it names, or in the robot frame `robot` for none; refused with
/// rejected, naming the entry and saying what to send, for an entry `read` refuses.
pub fn read_objects(
    raw: &apply_collision_objects::RequestData,
    robot: &FrameName,
) -> Result<Vec<ObjectRead>, RequestError> {
    (raw.objects.iter().enumerate())
        .map(|(k, object)| {
            read(object, robot).map_err(|e| format!("objects[{k}] ({:?}): {e}", object.id))
        })
        .collect::<Result<Vec<_>, String>>()
        .map_err(RequestError::Rejected)
}

/// The entries `read`, in order, each pose of an add or a move placed by `place` in the root of
/// its frame's chain at its timestamp and in the robot frame; or the failure of the first
/// placement `place` cannot make, naming its object.
pub fn place_objects(
    read: Vec<ObjectRead>,
    place: &ObjectPlacer,
) -> Result<Vec<ObjectEntry>, UnplacedObjects> {
    let placed = |id: &str, pose: &Stamped<Pose>| {
        place(pose)
            .map(|(in_root, in_robot)| (in_root, Isometry3::from(in_robot)))
            .map_err(|error| UnplacedObjects {
                ids: vec![id.to_string()],
                error: Box::new(error),
            })
    };
    read.into_iter()
        .map(|read| {
            Ok(match read {
                ObjectRead::Add { id, pose, shapes } => {
                    let (in_root, pose) = placed(&id, &pose)?;
                    ObjectEntry {
                        request: ObjectRequest::Add { id, pose, shapes },
                        in_root: Some(in_root),
                    }
                }
                ObjectRead::Move { id, pose } => {
                    let (in_root, pose) = placed(&id, &pose)?;
                    ObjectEntry {
                        request: ObjectRequest::Move { id, pose },
                        in_root: Some(in_root),
                    }
                }
                ObjectRead::Remove { id } => ObjectEntry {
                    request: ObjectRequest::Remove { id },
                    in_root: None,
                },
            })
        })
        .collect()
}

/// What `object` reads, as its operation names it, its pose in the robot frame `robot` when it
/// names no frame; refused, saying what to send or to leave out, for an operation the contract
/// does not name, a field its operation does not read, an add or a move with no position or
/// orientation, an add with no shapes, and a field that does not parse.
fn read(
    object: &apply_collision_objects::ApplyCollisionObjectsObjectsItem,
    robot: &FrameName,
) -> Result<ObjectRead, String> {
    let id = object.id.clone();
    match object.operation.as_str() {
        "add" => Ok(ObjectRead::Add {
            id,
            pose: pose_of(object, robot)?,
            shapes: shapes_of(object)?,
        }),
        "move" => {
            refuse_unread(
                "\"move\" reads id, frame, timestamp, position and orientation",
                &[("shapes", object.shapes.is_some())],
            )?;
            Ok(ObjectRead::Move {
                id,
                pose: pose_of(object, robot)?,
            })
        }
        "remove" => {
            refuse_unread(
                "\"remove\" reads id alone",
                &[
                    ("frame", object.frame.is_some()),
                    ("timestamp", object.timestamp.is_some()),
                    ("position", object.position.is_some()),
                    ("orientation", object.orientation.is_some()),
                    ("shapes", object.shapes.is_some()),
                ],
            )?;
            Ok(ObjectRead::Remove { id })
        }
        given => Err(format!(
            "operation is {given:?}; it is \"add\", \"move\" or \"remove\""
        )),
    }
}

/// The refusal of a request whose case `reads` what it names, saying to `act` on each field of
/// `fields` whose flag is set: "send" a field the case reads and the request leaves out, or
/// "leave out" a field the request gives and the case does not read.
fn case_refusal(reads: &str, act: &str, fields: &[(&str, bool)]) -> String {
    let flagged: Vec<&str> = (fields.iter())
        .filter_map(|&(name, flagged)| flagged.then_some(name))
        .collect();
    format!("{reads}: {act} {}", listed(&flagged, "and"))
}

/// Refuses a request that gives a field of `given`, each flagged when the request gives it,
/// which its case, reading what `reads` names, does not read.
fn refuse_unread(reads: &str, given: &[(&str, bool)]) -> Result<(), String> {
    if given.iter().any(|&(_, present)| present) {
        return Err(case_refusal(reads, "leave out", given));
    }
    Ok(())
}

/// The pose an add or a move reads: in its frame, or in the robot frame `robot` for none, at
/// its timestamp, or at the latest time for none, its position and its orientation.
fn pose_of(
    object: &apply_collision_objects::ApplyCollisionObjectsObjectsItem,
    robot: &FrameName,
) -> Result<Stamped<Pose>, String> {
    let (Some(position), Some(orientation)) = (object.position, object.orientation) else {
        return Err(case_refusal(
            &format!("\"{}\" reads position and orientation", object.operation),
            "send",
            &[
                ("position", object.position.is_none()),
                ("orientation", object.orientation.is_none()),
            ],
        ));
    };
    let pose = Pose::parse(position, orientation).map_err(|e| e.to_string())?;
    let frame = frame_or_robot(object.frame.as_deref(), robot);
    Stamped::parse(frame, object.timestamp, pose).map_err(|e| e.to_string())
}

/// The shapes an add reads, each posed relative to the object's pose; refused, naming the shape
/// by its place in shapes, for a shape `shape_fields` refuses.
fn shapes_of(
    object: &apply_collision_objects::ApplyCollisionObjectsObjectsItem,
) -> Result<Vec<ShapeFields>, String> {
    let shapes = (object.shapes.as_ref())
        .ok_or_else(|| "\"add\" reads shapes: send one or more".to_string())?;
    (shapes.iter().enumerate())
        .map(|(k, shape)| shape_fields(shape).map_err(|e| format!("shapes[{k}]: {e}")))
        .collect()
}

/// The fields `shape` reads by its kind, in the library's form: a box's, a sphere's or a
/// cylinder's dimensions, and a mesh's vertices, three coordinates each, and its triangles, the
/// fields its kind does not read empty; refused, saying what to send or to leave out, for a
/// field its kind reads that it leaves out, a field its kind does not read, and a pose that does
/// not parse. A kind the contract does not name keeps each field it gives, and the scene refuses
/// it.
fn shape_fields(
    shape: &apply_collision_objects::ApplyCollisionObjectsObjectsItemShapesItem,
) -> Result<ShapeFields, String> {
    let pose = Pose::parse(shape.position, shape.orientation).map_err(|e| e.to_string())?;
    let fields =
        |dimensions: Vec<f64>, mesh_vertices: Vec<f64>, mesh_triangles: Vec<u32>| ShapeFields {
            kind: shape.kind.clone(),
            dimensions,
            mesh_vertices,
            mesh_triangles,
            position: pose.position().position(),
            orientation: pose.orientation().to_xyzw(),
        };
    match shape.kind.as_str() {
        "mesh" => {
            let reads = "a mesh reads mesh_vertices and mesh_triangles";
            refuse_unread(reads, &[("dimensions", shape.dimensions.is_some())])?;
            let (Some(mesh_vertices), Some(mesh_triangles)) =
                (&shape.mesh_vertices, &shape.mesh_triangles)
            else {
                return Err(case_refusal(
                    reads,
                    "send",
                    &[
                        ("mesh_vertices", shape.mesh_vertices.is_none()),
                        ("mesh_triangles", shape.mesh_triangles.is_none()),
                    ],
                ));
            };
            Ok(fields(
                Vec::new(),
                flat_vertices(mesh_vertices),
                mesh_triangles.clone(),
            ))
        }
        kind @ ("box" | "sphere" | "cylinder") => {
            let reads = format!("a {kind} reads dimensions");
            refuse_unread(
                &reads,
                &[
                    ("mesh_vertices", shape.mesh_vertices.is_some()),
                    ("mesh_triangles", shape.mesh_triangles.is_some()),
                ],
            )?;
            let dimensions = (shape.dimensions.clone())
                .ok_or_else(|| case_refusal(&reads, "send", &[("dimensions", true)]))?;
            Ok(fields(dimensions, Vec::new(), Vec::new()))
        }
        _ => Ok(fields(
            shape.dimensions.clone().unwrap_or_default(),
            flat_vertices(shape.mesh_vertices.as_deref().unwrap_or_default()),
            shape.mesh_triangles.clone().unwrap_or_default(),
        )),
    }
}

/// A mesh's vertices, three coordinates each, as the library holds them.
fn flat_vertices(
    vertices: &[apply_collision_objects::ApplyCollisionObjectsObjectsItemShapesItemMeshVerticesItem],
) -> Vec<f64> {
    vertices.iter().flat_map(|v| v.position).collect()
}

/// The origin of a frame, as a pose.
pub fn origin() -> Pose {
    Pose::new(
        Point::parse([0.0; 3]).expect("the origin is finite"),
        UnitQuaternion::IDENTITY,
    )
}

/// An apply_attached_collision_object request as its operation reads it: an attach its object,
/// its link and its touch links, an empty list for none besides the link, and a detach its
/// object alone; refused with rejected, saying what to send or to leave out, for an operation
/// the contract does not name, an attach with no link or no touch links, and a detach that
/// gives a link or touch links.
pub fn attach_request(
    raw: &apply_attached_collision_object::RequestData,
) -> Result<AttachRequest, RequestError> {
    let object_id = raw.object_id.clone();
    match raw.operation.as_str() {
        "attach" => {
            let (Some(link_name), Some(touch_links)) = (&raw.link_name, &raw.touch_links) else {
                return Err(RequestError::Rejected(case_refusal(
                    "\"attach\" reads link_name and touch_links, [] for none besides link_name",
                    "send",
                    &[
                        ("link_name", raw.link_name.is_none()),
                        ("touch_links", raw.touch_links.is_none()),
                    ],
                )));
            };
            Ok(AttachRequest::Attach {
                object_id,
                link_name: link_name.clone(),
                touch_links: touch_links.clone(),
            })
        }
        "detach" => {
            refuse_unread(
                "\"detach\" reads object_id alone",
                &[
                    ("link_name", raw.link_name.is_some()),
                    ("touch_links", raw.touch_links.is_some()),
                ],
            )?;
            Ok(AttachRequest::Detach { object_id })
        }
        given => Err(RequestError::Rejected(format!(
            "operation is {given:?}; it is \"attach\" or \"detach\""
        ))),
    }
}

/// The shapes of an object as get_planning_scene answers them, each an item of the
/// generated type `$item`, its mesh's vertices items of `$vertex`.
macro_rules! shape_items {
    ($item:ident, $vertex:ident, $shapes:expr) => {
        $shapes
            .into_iter()
            .map(|shape: ShapeFields| $item {
                kind: shape.kind,
                dimensions: shape.dimensions,
                mesh_vertices: (shape.mesh_vertices.chunks_exact(3))
                    .map(|v| $vertex {
                        position: [v[0], v[1], v[2]],
                    })
                    .collect(),
                mesh_triangles: shape.mesh_triangles,
                position: shape.position,
                orientation: shape.orientation,
            })
            .collect()
    };
}

/// get_planning_scene's answer of the scene's `snapshot`: each object no link carries in
/// `frame`, the robot frame, at `timestamp`, and each attached object in the link that
/// carries it.
pub fn scene_response(snapshot: SceneSnapshot, frame: String, timestamp: SystemTime) -> Response {
    let objects = snapshot
        .objects
        .into_iter()
        .map(|object| ResponseObjectsItem {
            id: object.id,
            position: object.position,
            orientation: object.orientation,
            shapes: shape_items!(
                ResponseObjectsItemShapesItem,
                ResponseObjectsItemShapesItemMeshVerticesItem,
                object.shapes
            ),
        })
        .collect();
    let attached_objects = snapshot
        .attached_objects
        .into_iter()
        .map(|attached| ResponseAttachedObjectsItem {
            id: attached.object.id,
            frame: attached.link_name,
            touch_links: attached.touch_links,
            position: attached.object.position,
            orientation: attached.object.orientation,
            shapes: shape_items!(
                ResponseAttachedObjectsItemShapesItem,
                ResponseAttachedObjectsItemShapesItemMeshVerticesItem,
                attached.object.shapes
            ),
        })
        .collect();
    let allowed_pairs = snapshot
        .allowed_pairs
        .into_iter()
        .map(|[name_a, name_b]| ResponseAllowedPairsItem { name_a, name_b })
        .collect();
    Response::new(
        frame,
        timestamp,
        objects,
        attached_objects,
        allowed_pairs,
        snapshot.world_clearance_m,
        snapshot.self_clearance_m,
        snapshot.voxel_size_m,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use apply_collision_objects::{
        ApplyCollisionObjectsObjectsItem as Object,
        ApplyCollisionObjectsObjectsItemShapesItem as Shape,
        ApplyCollisionObjectsObjectsItemShapesItemMeshVerticesItem as Vertex,
    };

    use crate::robot::tests::OPENARM_V2;

    /// The left arm's grasp link.
    const GRASP_LINK: &str = "openarm_left_tcp";

    /// The message of a refusal with rejected.
    fn rejected(error: RequestError) -> String {
        match error {
            RequestError::Rejected(message) => message,
            RequestError::Unplaced(error) => panic!("a refusal with rejected, not {error}"),
        }
    }

    /// A shape of `kind` at its object's origin, with the fields it gives.
    fn shape(
        kind: &str,
        dimensions: Option<Vec<f64>>,
        mesh_vertices: Option<Vec<[f64; 3]>>,
        mesh_triangles: Option<Vec<u32>>,
    ) -> Shape {
        Shape {
            kind: kind.to_string(),
            dimensions,
            mesh_vertices: mesh_vertices.map(|vertices| {
                (vertices.into_iter())
                    .map(|position| Vertex { position })
                    .collect()
            }),
            mesh_triangles,
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// A sphere of radius 5 cm.
    fn ball() -> Shape {
        shape("sphere", Some(vec![0.05]), None, None)
    }

    /// The entry `operation` of the object "cup" that gives its id and operation alone.
    fn bare(operation: &str) -> Object {
        Object {
            id: "cup".to_string(),
            operation: operation.to_string(),
            frame: None,
            timestamp: None,
            position: None,
            orientation: None,
            shapes: None,
        }
    }

    /// The entry `operation` of the object "cup" at the origin of the robot frame, with
    /// `shapes`.
    fn placed(operation: &str, shapes: Option<Vec<Shape>>) -> Object {
        Object {
            position: Some([0.0; 3]),
            orientation: Some([0.0, 0.0, 0.0, 1.0]),
            shapes,
            ..bare(operation)
        }
    }

    /// The refusal of a request of `objects`, or none when it reads.
    fn refusal(objects: Vec<Object>) -> Option<String> {
        let request = apply_collision_objects::RequestData { objects };
        read_objects(&request, &OPENARM_V2.frame)
            .err()
            .map(rejected)
    }

    /// The shapes the add of the object "cup" with `shapes` reads, or its refusal.
    fn added(shapes: Vec<Shape>) -> Result<Vec<ShapeFields>, String> {
        let request = apply_collision_objects::RequestData {
            objects: vec![placed("add", Some(shapes))],
        };
        let mut read = read_objects(&request, &OPENARM_V2.frame).map_err(rejected)?;
        match read.remove(0) {
            ObjectRead::Add { shapes, .. } => Ok(shapes),
            ObjectRead::Move { .. } | ObjectRead::Remove { .. } => panic!("an add reads an add"),
        }
    }

    // A box, a sphere and a cylinder read their dimensions, and a mesh its vertices, three
    // coordinates each, and its triangles; the fields a kind does not read, which it leaves
    // out, are empty in the library's form.
    #[test]
    fn each_kind_reads_the_fields_it_reads() {
        let triangle = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let read = added(vec![
            shape("box", Some(vec![0.1, 0.2, 0.3]), None, None),
            ball(),
            shape("cylinder", Some(vec![0.2, 0.05]), None, None),
            shape("mesh", None, Some(triangle), Some(vec![0, 1, 2])),
        ])
        .expect("every shape reads");
        type Fields<'a> = (&'a str, &'a [f64], &'a [f64], &'a [u32]);
        let fields: Vec<Fields<'_>> = read
            .iter()
            .map(|shape| {
                (
                    shape.kind.as_str(),
                    shape.dimensions.as_slice(),
                    shape.mesh_vertices.as_slice(),
                    shape.mesh_triangles.as_slice(),
                )
            })
            .collect();
        let expected: [Fields<'_>; 4] = [
            ("box", &[0.1, 0.2, 0.3], &[], &[]),
            ("sphere", &[0.05], &[], &[]),
            ("cylinder", &[0.2, 0.05], &[], &[]),
            (
                "mesh",
                &[],
                &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                &[0, 1, 2],
            ),
        ];
        assert_eq!(fields, expected);
    }

    // A shape that leaves out a field its kind reads is refused with rejected, the message
    // naming its object and its shape by their places and each field to send.
    #[test]
    fn a_shape_that_leaves_out_a_field_its_kind_reads_is_refused() {
        assert_eq!(
            added(vec![ball(), shape("box", None, None, None)]),
            Err(
                "objects[0] (\"cup\"): shapes[1]: a box reads dimensions: send dimensions"
                    .to_string()
            )
        );
        assert_eq!(
            added(vec![shape("mesh", None, None, Some(vec![0, 1, 2]))]),
            Err(
                "objects[0] (\"cup\"): shapes[0]: a mesh reads mesh_vertices and mesh_triangles: \
                 send mesh_vertices"
                    .to_string()
            )
        );
        assert_eq!(
            added(vec![shape("mesh", None, None, None)]),
            Err(
                "objects[0] (\"cup\"): shapes[0]: a mesh reads mesh_vertices and mesh_triangles: \
                 send mesh_vertices and mesh_triangles"
                    .to_string()
            )
        );
    }

    // A shape that gives a field its kind does not read, the empty placeholder among them, is
    // refused with rejected, the message naming its object and its shape by their places and
    // each field to leave out.
    #[test]
    fn a_shape_that_gives_a_field_its_kind_does_not_read_is_refused() {
        assert_eq!(
            added(vec![
                ball(),
                shape(
                    "cylinder",
                    Some(vec![0.2, 0.05]),
                    Some(Vec::new()),
                    Some(Vec::new())
                ),
            ]),
            Err(
                "objects[0] (\"cup\"): shapes[1]: a cylinder reads dimensions: leave out \
                 mesh_vertices and mesh_triangles"
                    .to_string()
            )
        );
        assert_eq!(
            added(vec![shape(
                "sphere",
                Some(vec![0.05]),
                None,
                Some(vec![0, 1, 2])
            )]),
            Err(
                "objects[0] (\"cup\"): shapes[0]: a sphere reads dimensions: leave out \
                 mesh_triangles"
                    .to_string()
            )
        );
        let triangle = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(
            added(vec![shape(
                "mesh",
                Some(Vec::new()),
                Some(triangle),
                Some(vec![0, 1, 2])
            )]),
            Err(
                "objects[0] (\"cup\"): shapes[0]: a mesh reads mesh_vertices and mesh_triangles: \
                 leave out dimensions"
                    .to_string()
            )
        );
    }

    // A move reads its pose alone and a remove its id alone: each that gives a field it does
    // not read is refused with rejected, the message naming the object by its place and each
    // field to leave out; one that gives none reads.
    #[test]
    fn an_operation_refuses_a_field_it_does_not_read() {
        assert_eq!(refusal(vec![placed("move", None), bare("remove")]), None);
        assert_eq!(
            refusal(vec![bare("remove"), placed("move", Some(vec![ball()]))]),
            Some(
                "objects[1] (\"cup\"): \"move\" reads id, frame, timestamp, position and \
                 orientation: leave out shapes"
                    .to_string()
            )
        );
        let posed_removal = Object {
            frame: Some(OPENARM_V2.frame.to_string()),
            timestamp: Some(SystemTime::UNIX_EPOCH),
            ..placed("remove", Some(Vec::new()))
        };
        assert_eq!(
            refusal(vec![posed_removal]),
            Some(
                "objects[0] (\"cup\"): \"remove\" reads id alone: leave out frame, timestamp, \
                 position, orientation and shapes"
                    .to_string()
            )
        );
        let shaped_removal = Object {
            shapes: Some(Vec::new()),
            ..bare("remove")
        };
        assert_eq!(
            refusal(vec![shaped_removal]),
            Some("objects[0] (\"cup\"): \"remove\" reads id alone: leave out shapes".to_string())
        );
    }

    /// The request of `operation` on the object "cup" with the link and the touch links it
    /// gives.
    fn attachment(
        operation: &str,
        link_name: Option<&str>,
        touch_links: Option<&[&str]>,
    ) -> Result<AttachRequest, String> {
        attach_request(&apply_attached_collision_object::RequestData {
            object_id: "cup".to_string(),
            link_name: link_name.map(str::to_string),
            touch_links: touch_links
                .map(|links| links.iter().map(|link| link.to_string()).collect()),
            operation: operation.to_string(),
        })
        .map_err(rejected)
    }

    /// The attach of the object "cup" to the left grasp link, touching `touch_links`.
    fn attached_to_the_grasp_link(touch_links: &[&str]) -> AttachRequest {
        AttachRequest::Attach {
            object_id: "cup".to_string(),
            link_name: GRASP_LINK.to_string(),
            touch_links: touch_links.iter().map(|link| link.to_string()).collect(),
        }
    }

    // An attach reads its link and its touch links, an empty list being none besides the link.
    #[test]
    fn an_attach_reads_its_link_and_its_touch_links() {
        let fingers = ["openarm_left_left_finger", "openarm_left_right_finger"];
        assert_eq!(
            attachment("attach", Some(GRASP_LINK), Some(&fingers)),
            Ok(attached_to_the_grasp_link(&fingers))
        );
        assert_eq!(
            attachment("attach", Some(GRASP_LINK), Some(&[])),
            Ok(attached_to_the_grasp_link(&[]))
        );
    }

    // An attach that leaves out its link or its touch links is refused with rejected, naming
    // each to send, and [] as the touch links of an attach that touches nothing else.
    #[test]
    fn an_attach_that_leaves_out_its_link_or_its_touch_links_is_refused() {
        let reads = "\"attach\" reads link_name and touch_links, [] for none besides link_name";
        assert_eq!(
            attachment("attach", None, Some(&[])),
            Err(format!("{reads}: send link_name"))
        );
        assert_eq!(
            attachment("attach", Some(GRASP_LINK), None),
            Err(format!("{reads}: send touch_links"))
        );
        assert_eq!(
            attachment("attach", None, None),
            Err(format!("{reads}: send link_name and touch_links"))
        );
    }

    // A detach reads its object alone: one that gives a link or touch links, the placeholders
    // of an empty link and an empty list among them, is refused with rejected, naming each
    // to leave out.
    #[test]
    fn a_detach_refuses_a_link_and_touch_links() {
        let detached = Ok(AttachRequest::Detach {
            object_id: "cup".to_string(),
        });
        assert_eq!(attachment("detach", None, None), detached);
        assert_eq!(
            attachment("detach", Some(""), None),
            Err("\"detach\" reads object_id alone: leave out link_name".to_string())
        );
        assert_eq!(
            attachment("detach", None, Some(&[])),
            Err("\"detach\" reads object_id alone: leave out touch_links".to_string())
        );
        assert_eq!(
            attachment("detach", Some(GRASP_LINK), Some(&["nowhere"])),
            Err(
                "\"detach\" reads object_id alone: leave out link_name and touch_links".to_string()
            )
        );
    }
}
