"""RML63II + Revo2 MJCF assembly. All coordinates and commands are SI."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
FINGERS = ("thumb", "index", "middle", "ring")
OFFSET = 0.099  # hinge plane to knob center
EDGE = 0.060    # knob to free edge
GAP = 0.003     # clearance between free edge and strike
HALF_H = 0.23
HALF_T = 0.014


def config():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def xyz(*v):
    return " ".join(map(str, v))


def build(cfg):
    p, dr = cfg["sim"], cfg["domain"]
    assets = ROOT / "assets"
    root = ET.parse(assets / "arm/rml63_dynamics.xml").getroot()
    hand = ET.parse(assets / "hand/hand.xml").getroot()
    root.set("model", "RML63II Revo2 | TMA")
    root.remove(root.find("keyframe"))
    compiler = root.find("compiler")
    compiler.attrib.pop("meshdir")
    compiler.set("balanceinertia", "true")
    for obj, folder in [(root, "arm/upstream/meshes"), (hand, "hand")]:
        for mesh in obj.findall("asset/mesh"):
            mesh.set("file", str(assets / folder / mesh.get("file")))
    arm = ET.parse(assets / "arm/rml63_mujoco.urdf")
    for joint in root.findall(".//body/joint"):
        limit = arm.find(f"./joint[@name='{joint.get('name')}']/limit")
        joint.set("user", limit.get("velocity"))
    # Each RealMan visual has an identical collision mesh.
    for geom in root.findall(".//body/geom"):
        if geom.get("name").endswith("_collision"):
            geom.set("rgba", "0 0 0 0")
            geom.set("group", "3")
    palm = hand.find("worldbody/body")
    palm.remove(palm.find("freejoint"))
    palm.set("pos", xyz(*p["mount_xyz"]))
    palm.set("quat", xyz(*p["mount_quat"]))
    root.find(".//body[@name='link_6']").append(palm)
    root.append(hand.find("default"))
    root.find("asset").extend(hand.find("asset"))
    root.find("actuator").extend(hand.find("actuator"))
    root.append(hand.find("equality"))
    for eq in root.findall("equality/joint"):
        eq.set("solimp", xyz(*p["constraint_impedance"]))
    for joint in root.findall(".//body/joint"):
        joint.set("solimplimit", xyz(*p["constraint_impedance"]))
        joint.set("solreflimit", ".010 1")
    # Outward is +Z on the thumb, +X on the other three touch meshes.
    for i, finger in enumerate(FINGERS):
        pad = palm.find(f".//body[@name='right_{finger}_touch_link']")
        ET.SubElement(pad, "site", name=finger, size=".001", rgba="0 0 0 0",
                      xyaxes="1 0 0 0 1 0" if i == 0 else "0 1 0 0 0 1")

    dt = 1 / p["physics_hz"]
    root.find("option").attrib.update(timestep=str(dt), cone="elliptic", impratio=str(p["impratio"]),
                                      iterations=str(p["iterations"]), ls_iterations=str(p["ls_iterations"]))
    ET.SubElement(root, "statistic", center=".36 0 .40", extent="1.35")
    view = ET.SubElement(root, "visual")
    ET.SubElement(view, "global", **{"offwidth": "960", "offheight": "640",
                                     "azimuth": "-58", "elevation": "-17"})
    ET.SubElement(view, "headlight", ambient=".43 .43 .43", diffuse=".52 .52 .52",
                  specular=".15 .15 .15")
    ET.SubElement(root.find("asset"), "texture", type="skybox", builtin="gradient",
                  rgb1=".12 .18 .27", rgb2=".34 .44 .54", width="256", height="256")
    ET.SubElement(root.find("asset"), "texture", name="tile", type="2d", builtin="checker",
                  rgb1=".29 .34 .40", rgb2=".31 .36 .42", width="256", height="256")
    ET.SubElement(root.find("asset"), "material", name="ground", texture="tile", texrepeat="4 4",
                  texuniform="true")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -0.5 1.6", dir=".2 .3 -1", diffuse=".55 .55 .55")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", material="ground")

    # The door faces -X. Viewed by the robot the hinge is on the left.
    x, y, z = p["center"]
    frame = ET.SubElement(world, "body", name="frame", mocap="true", pos=xyz(x + OFFSET, y, z))
    lever, mass = dr["lever"][0], dr["mass"][0]
    half = (lever + EDGE) / 2
    strike = -EDGE - GAP
    overlap = p["latch_overlap"]
    release = np.deg2rad(p["release_deg"])
    limit = np.deg2rad(p["max_knob_deg"])
    travel = overlap / release
    spring, preload = dr["stiffness"][0], dr["preload"][0]
    radius, ratio = dr["radius"][0], dr["ratio"][0]
    metal = ".28 .33 .38 1"

    def box(body, name, pos, size, color=metal):
        ET.SubElement(body, "geom", type="box", name=name, pos=xyz(*pos), size=xyz(*size),
                      rgba=color, solref=".010 1", solimp=".98 .999 .001")

    # A real pocket: two cheeks, lintel, sill and a back wall. The panel
    # clears the jamb but the extended bolt collides with its +X cheek.
    box(frame, "strike", (.009, strike-.014, 0), (.017, .014, HALF_H))
    box(frame, "lip", (-.037, strike-.014, 0), (.017, .014, HALF_H))
    box(frame, "back", (-.014, strike-.033, 0), (.040, .005, HALF_H))
    for sign, name in [(1, "top"), (-1, "bottom")]:
        box(frame, name, (-.014, strike-.014, sign*(HALF_H+.012)/2),
            (.006, .014, (HALF_H-.012)/2))
        box(frame, name+"_rail", (-.014, (lever-EDGE)/2, sign*(HALF_H+.016)),
            (.040, half+.041, .012))
    box(frame, "post", (-.014, lever+.022, 0), (.040, .018, HALF_H))
    door = ET.SubElement(frame, "body", name="panel", pos=xyz(0, lever, 0))
    ET.SubElement(door, "inertial", pos=xyz(-HALF_T, -half, 0), mass=str(mass),
                  diaginertia=xyz(mass*(half**2+HALF_H**2)/3, mass*(HALF_T**2+HALF_H**2)/3,
                                  mass*(HALF_T**2+half**2)/3))
    hard = dict(solreflimit=".004 1", solimplimit=".999 .9999 .001")
    ET.SubElement(door, "joint", name="hinge", axis="0 0 1", damping=".10",
                  range=xyz(0, np.deg2rad(p["max_hinge_deg"])), **hard)
    box(door, "wood", (-HALF_T, -half, 0), (HALF_T, half, HALF_H), ".66 .42 .23 1")
    knob = ET.SubElement(door, "body", name="knob", pos=xyz(-OFFSET, -lever, 0))
    ET.SubElement(knob, "inertial", mass=".16", pos=".02 0 0", diaginertia=".00008 .00017 .00017")
    ET.SubElement(knob, "joint", name="turn", axis="1 0 0", stiffness=str(spring),
                  springref=str(-preload/spring), damping=".01", range=xyz(0, limit), **hard)
    ET.SubElement(knob, "geom", name="rim", type="ellipsoid", size=xyz(radius*ratio, radius, radius),
                  rgba=".82 .65 .31 1", condim="4", priority="2", solref=".010 1",
                  friction=xyz(dr["slide"][0], dr["spin"][0], .0001))
    ET.SubElement(knob, "geom", name="shaft", type="cylinder", fromto="0 0 0 .071 0 0",
                  size=".009", rgba=metal)
    bolt = ET.SubElement(door, "body", name="bolt", pos=xyz(-HALF_T, -lever-EDGE-GAP-overlap+.018, 0))
    ET.SubElement(bolt, "inertial", mass=".025", pos="0 0 0", diaginertia=".000003 .0000008 .000003")
    ET.SubElement(bolt, "joint", name="slide", type="slide", axis="0 1 0", damping=".5",
                  range=xyz(0, travel*limit), **hard)
    box(bolt, "latch", (0, 0, 0), (.005, .018, .008), ".86 .72 .45 1")
    ET.SubElement(root.find("equality"), "joint", joint1="slide", joint2="turn",
                  polycoef=xyz(0, travel, 0, 0, 0), solref=".004 1", solimp=xyz(*p["constraint_impedance"]))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def transmission(m):
    # All joints in the assembled scene are scalar.
    active = m.actuator_trnid[:, 0]
    passive, driver = m.eq_obj1id[:-1], m.eq_obj2id[:-1]
    ratio = m.eq_data[:-1, 1]
    speed = m.jnt_user[:, 0].copy()
    speed[driver] = np.minimum(speed[driver], speed[passive]/abs(ratio))
    return active, passive, driver, ratio, speed[active]
