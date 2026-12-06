"""Gato doméstico naranja y blanco, procedural.

1. La forma se define como unión suave de primitivas (elipsoides y conos redondeados) en un
   campo de distancias con signo (SDF) y se poligoniza con marching cubes.
2. Esqueleto de Blender con columna, cuello, cabeza, mandíbula, cola (8 huesos), patas con IK.
3. Pesos de deformación calculados por regiones + distancia a hueso, suavizados en la malla.
4. Patrón de pelaje (atigrado naranja + blanco en pecho, vientre, hocico y "calcetines")
   guardado como atributo de color y usado tanto por la piel como por el pelo (partículas).

Ejes locales: +X hacia delante, +Y a la izquierda del gato, +Z arriba. Origen en el suelo.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from skimage import measure

# ------------------------------------------------------------------ primitivas SDF
H = np.array([0.268, 0.0, 0.322])          # centro de la cabeza (reposo)
EYE_OFF = np.array([0.038, 0.0215, 0.007])  # ojo izquierdo relativo a H
EYE_R = 0.0098


def _ell(c, r):
    return ("ell", np.array(c, float), np.array(r, float))


def _cone(a, b, ra, rb):
    return ("cone", np.array(a, float), np.array(b, float), ra, rb)


def _parts():
    P = {}
    # tronco
    P["costillas"] = (_ell((0.07, 0, 0.205), (0.125, 0.074, 0.083)), "torso")
    P["vientre"] = (_ell((-0.06, 0, 0.19), (0.12, 0.068, 0.072)), "vientre")
    P["grupa"] = (_ell((-0.155, 0, 0.205), (0.075, 0.07, 0.075)), "grupa")
    P["pecho"] = (_ell((0.155, 0, 0.195), (0.06, 0.062, 0.078)), "pecho")
    P["cuello"] = (_cone((0.17, 0, 0.235), (0.245, 0, 0.305), 0.052, 0.04), "cuello")
    # cabeza
    h = H
    P["craneo"] = (_ell(h, (0.047, 0.046, 0.041)), "cabeza")
    P["frente"] = (_ell(h + (0.018, 0, 0.012), (0.034, 0.039, 0.029)), "cabeza")
    P["mejilla_L"] = (_ell(h + (0.012, 0.027, -0.017), (0.034, 0.027, 0.027)), "cabeza")
    P["mejilla_R"] = (_ell(h + (0.012, -0.027, -0.017), (0.034, 0.027, 0.027)), "cabeza")
    P["almohadilla_L"] = (_ell(h + (0.043, 0.0105, -0.019), (0.019, 0.016, 0.015)), "hocico")
    P["almohadilla_R"] = (_ell(h + (0.043, -0.0105, -0.019), (0.019, 0.016, 0.015)), "hocico")
    P["puente"] = (_ell(h + (0.045, 0, -0.002), (0.017, 0.011, 0.013)), "hocico")
    P["menton"] = (_ell(h + (0.035, 0, -0.034), (0.019, 0.014, 0.0105)), "menton")
    # patas delanteras
    for s, sg in (("L", 1), ("R", -1)):
        y = 0.046 * sg
        P["brazo_" + s] = (_cone((0.14, y, 0.20), (0.112, y * 1.04, 0.11), 0.036, 0.022), "bd_" + s)
        P["antebrazo_" + s] = (_cone((0.112, y * 1.04, 0.11), (0.125, y, 0.032), 0.02, 0.0145), "bd_" + s)
        P["mano_" + s] = (_ell((0.138, y, 0.014), (0.024, 0.0175, 0.0145)), "bd_" + s)
        y2 = 0.05 * sg
        P["muslo_" + s] = (_cone((-0.15, y2, 0.195), (-0.092, y2 * 1.1, 0.122), 0.052, 0.03), "bt_" + s)
        P["pierna_" + s] = (_cone((-0.092, y2 * 1.1, 0.122), (-0.188, y2, 0.062), 0.024, 0.0145), "bt_" + s)
        P["metatarso_" + s] = (_cone((-0.188, y2, 0.062), (-0.168, y2, 0.018), 0.0145, 0.0135), "bt_" + s)
        P["pie_" + s] = (_ell((-0.152, y2, 0.0135), (0.027, 0.0175, 0.0135)), "bt_" + s)
    # cola (en reposo: recta hacia atrás y algo hacia abajo)
    P["cola"] = (_cone((-0.205, 0, 0.205), (-0.48, 0, 0.13), 0.02, 0.0135), "cola")
    return P


TAIL_A = np.array([-0.205, 0, 0.205])
TAIL_B = np.array([-0.48, 0, 0.13])


def _sd(prim, p):
    if prim[0] == "ell":
        c, r = prim[1], prim[2]
        q = (p - c) / r
        k0 = np.linalg.norm(q, axis=-1)
        k1 = np.linalg.norm((p - c) / (r * r), axis=-1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    _, a, b, ra, rb = prim
    ba = b - a
    pa = p - a
    hh = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - hh[..., None] * ba, axis=-1) - (ra + (rb - ra) * hh)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def field(p, parts):
    d = None
    for name, (prim, grp) in parts.items():
        s = _sd(prim, p)
        k = 0.012 if grp in ("cabeza", "hocico", "menton") else 0.022
        if name.startswith(("mano", "pie", "antebrazo", "pierna", "metatarso")):
            k = 0.012
        d = s if d is None else _smin(d, s, k)
    # cuencas de los ojos
    for sg in (1, -1):
        c = H + EYE_OFF * np.array([1, sg, 1])
        e = np.linalg.norm(p - c, axis=-1) - (EYE_R + 0.0012)
        hh = np.clip(0.5 - 0.5 * (d + e) / 0.004, 0, 1)
        d = d * (1 - hh) + (-e) * hh + 0.004 * hh * (1 - hh)
    return d


def build_mesh_arrays(voxel=0.0024):
    parts = _parts()
    x = np.arange(-0.52, 0.36, voxel)
    y = np.arange(-0.11, 0.11, voxel)
    z = np.arange(-0.004, 0.39, voxel)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    D = np.empty(X.shape, np.float32)
    for i in range(X.shape[0]):       # por lonchas para limitar memoria
        D[i] = field(P[i], parts)
    verts, faces, normals, _ = measure.marching_cubes(D, 0.0, spacing=(voxel, voxel, voxel))
    verts += np.array([x[0], y[0], z[0]])
    return verts, faces, parts


# ------------------------------------------------------------------ esqueleto
def bone_defs():
    """(nombre, cabeza, cola, padre, deforma)"""
    B = []
    B.append(("raiz", (0, 0, 0), (0, 0, 0.08), None, False))
    B.append(("cadera", (-0.17, 0, 0.205), (-0.05, 0, 0.205), "raiz", True))
    B.append(("lumbar", (-0.05, 0, 0.205), (0.07, 0, 0.21), "cadera", True))
    B.append(("pecho", (0.07, 0, 0.21), (0.17, 0, 0.235), "lumbar", True))
    B.append(("cuello", (0.17, 0, 0.235), (0.235, 0, 0.30), "pecho", True))
    B.append(("cabeza", (0.235, 0, 0.30), tuple(H + (0.06, 0, 0.0)), "cuello", True))
    B.append(("mandibula", tuple(H + (0.0, 0, -0.022)), tuple(H + (0.045, 0, -0.036)), "cabeza", True))
    # cola
    n = 8
    prev = "cadera"
    for i in range(n):
        a = TAIL_A + (TAIL_B - TAIL_A) * i / n
        b = TAIL_A + (TAIL_B - TAIL_A) * (i + 1) / n
        nm = f"cola{i}"
        B.append((nm, tuple(a), tuple(b), prev, True))
        prev = nm
    for s, sg in (("L", 1), ("R", -1)):
        y = 0.046 * sg
        B.append(("hombro_" + s, (0.12, y * 0.5, 0.235), (0.14, y, 0.20), "pecho", True))
        B.append(("brazo_" + s, (0.14, y, 0.20), (0.112, y * 1.04, 0.11), "hombro_" + s, True))
        B.append(("antebrazo_" + s, (0.112, y * 1.04, 0.11), (0.125, y, 0.032), "brazo_" + s, True))
        B.append(("mano_" + s, (0.125, y, 0.032), (0.16, y, 0.008), "antebrazo_" + s, True))
        y2 = 0.05 * sg
        B.append(("muslo_" + s, (-0.15, y2, 0.195), (-0.092, y2 * 1.1, 0.122), "cadera", True))
        B.append(("pierna_" + s, (-0.092, y2 * 1.1, 0.122), (-0.188, y2, 0.062), "muslo_" + s, True))
        B.append(("metatarso_" + s, (-0.188, y2, 0.062), (-0.168, y2, 0.018), "pierna_" + s, True))
        B.append(("pie_" + s, (-0.168, y2, 0.018), (-0.13, y2, 0.008), "metatarso_" + s, True))
        # orejas (no deforman la malla: los objetos oreja se emparentan al hueso)
        B.append(("oreja_" + s, tuple(H + (0.004, 0.028 * sg, 0.032)), tuple(H + (0.008, 0.036 * sg, 0.07)),
                  "cabeza", False))
    return B


GROUP_BONES = {
    "torso": ["lumbar", "pecho", "cadera"],
    "vientre": ["cadera", "lumbar", "pecho"],
    "grupa": ["cadera", "lumbar", "muslo_L", "muslo_R", "cola0"],
    "pecho": ["pecho", "lumbar", "cuello", "hombro_L", "hombro_R", "brazo_L", "brazo_R"],
    "cuello": ["pecho", "cuello", "cabeza"],
    "cabeza": ["cabeza", "cuello"],
    "hocico": ["cabeza"],
    "menton": ["mandibula", "cabeza"],
    "cola": ["cadera"] + [f"cola{i}" for i in range(8)],
}
for _s in "LR":
    GROUP_BONES["bd_" + _s] = ["pecho", f"hombro_{_s}", f"brazo_{_s}", f"antebrazo_{_s}", f"mano_{_s}"]
    GROUP_BONES["bt_" + _s] = ["cadera", f"muslo_{_s}", f"pierna_{_s}", f"metatarso_{_s}", f"pie_{_s}"]


def _seg_dist(p, a, b):
    a = np.array(a); b = np.array(b)
    ba = b - a
    t = np.clip(((p - a) @ ba) / max(ba @ ba, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ba), axis=1)


def compute_weights(verts, faces, parts):
    bones = {b[0]: b for b in bone_defs() if b[4]}
    names = list(bones.keys())
    idx = {n: i for i, n in enumerate(names)}
    # región dominante por vértice
    pnames = list(parts.keys())
    dist_parts = np.stack([_sd(parts[n][0], verts) for n in pnames], 1)
    # pertenencia suave a cada región (evita grietas en las uniones)
    dmin = dist_parts.min(1, keepdims=True)
    memb = np.exp(-(dist_parts - dmin) / 0.0045)
    memb[memb < 1e-3] = 0
    W = np.zeros((len(verts), len(names)), np.float32)
    bd = np.stack([_seg_dist(verts, bones[n][1], bones[n][2]) for n in names], 1)
    for pi, pn in enumerate(pnames):
        grp = parts[pn][1]
        sel = memb[:, pi] > 0
        if not sel.any():
            continue
        cands = [idx[b] for b in GROUP_BONES[grp]]
        d = bd[sel][:, cands]
        w = 1.0 / np.maximum(d, 0.004) ** 4
        w /= w.sum(1, keepdims=True)
        rows = np.where(sel)[0]
        W[np.ix_(rows, cands)] += w * memb[sel, pi][:, None]
    W /= W.sum(1, keepdims=True)
    # suavizado laplaciano en la malla
    nv = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()
    Dinv = sp.diags(1.0 / np.maximum(deg, 1))
    M = Dinv @ A
    # zona de mandíbula y cabeza: menos suavizado para conservar formas
    for _ in range(30):
        W = 0.5 * W + 0.5 * (M @ W)
    W /= W.sum(1, keepdims=True)
    # quedarse con las 4 mayores
    if W.shape[1] > 4:
        thr = -np.sort(-W, 1)[:, 3:4]
        W[W < thr] = 0
        W /= W.sum(1, keepdims=True)
    return names, W


# ------------------------------------------------------------------ pelaje
def _hash_noise(p, scale, seed=0):
    """Ruido de valor 3D suave (trilineal) sin dependencias."""
    rng = np.random.default_rng(seed)
    g = rng.random((64, 64, 64)).astype(np.float32)
    q = p * scale
    i0 = np.floor(q).astype(int)
    f = q - i0
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * g[(i0[:, 0] + dx) % 64, (i0[:, 1] + dy) % 64, (i0[:, 2] + dz) % 64]
    return out


def coat_colors(verts, parts):
    """Devuelve (color lineal RGB, máscara blanca 0..1, factor de longitud de pelo)."""
    v = verts
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    n1 = _hash_noise(v, 60, 1)
    n2 = _hash_noise(v, 18, 2)
    white = np.zeros(len(v))
    # vientre y parte baja del tronco
    body = (x > -0.2) & (x < 0.2)
    white = np.maximum(white, np.clip((0.165 - z + (n2 - 0.5) * 0.03) / 0.02, 0, 1) * body)
    # pecho y garganta
    chest = np.clip((x - 0.16 + (n2 - 0.5) * 0.02) / 0.02, 0, 1) * np.clip((0.27 - z) / 0.02, 0, 1)
    white = np.maximum(white, chest * (x < 0.27))
    # calcetines blancos
    white = np.maximum(white, np.clip((0.07 - z + (n1 - 0.5) * 0.02) / 0.015, 0, 1))
    # hocico, barbilla y lista blanca en la nariz
    hx, hz = x - H[0], z - H[2]
    muzzle = np.clip((hx - 0.03) / 0.01, 0, 1) * np.clip((-0.012 - hz) / 0.008, 0, 1)
    white = np.maximum(white, muzzle * (x > 0.24))
    blaze = np.clip((0.006 - np.abs(y) + (hz) * 0.1) / 0.003, 0, 1) * np.clip((hx - 0.03) / 0.008, 0, 1) * (hz < 0.02)
    white = np.maximum(white, blaze * (x > 0.24))
    white = np.clip(white, 0, 1)
    # naranja atigrado
    orange = np.array([0.62, 0.20, 0.045])
    dark = np.array([0.34, 0.085, 0.018])
    pale = np.array([0.78, 0.38, 0.13])
    # rayas transversales en el lomo y flancos, anillos en cola y patas
    stripe_coord = x * 70 + n2 * 3.0 + np.abs(y) * 10
    tail = x < -0.21
    stripe_coord = np.where(tail, (-x) * 95 + n2 * 1.5, stripe_coord)
    legs = (z < 0.15) & ((x > 0.09) | (x < -0.08)) & ~tail
    stripe_coord = np.where(legs, z * 110 + n2 * 2.0, stripe_coord)
    head = x > 0.215
    stripe_coord = np.where(head, (y * 160) * (z > H[2] + 0.01) + (z - H[2]) * 30 + n2 * 2, stripe_coord)
    st = 0.5 + 0.5 * np.sin(stripe_coord)
    st = np.clip((st - 0.55) / 0.3, 0, 1)
    # las rayas se desvanecen hacia el vientre
    st *= np.clip((z - 0.12) / 0.06, 0, 1) * (1 - white)
    base = orange[None] * (0.85 + 0.3 * n1[:, None])
    # zonas más claras en mejillas y parte interna
    base = base + (pale - orange)[None] * np.clip((0.19 - z) / 0.05, 0, 1)[:, None] * 0.5
    col = base * (1 - st[:, None]) + dark[None] * st[:, None]
    whitec = np.array([0.80, 0.77, 0.71]) * (0.95 + 0.1 * n1[:, None])
    col = col * (1 - white[:, None]) + whitec * white[:, None]
    # longitud de pelo relativa
    length = np.ones(len(v))
    length = np.where(x > 0.24, 0.75, length)                       # cara
    length = np.where(z < 0.04, 0.5, length)                         # patas
    length = np.where(tail, 1.25, length)
    length = np.where((x > 0.12) & (x < 0.24) & (z < 0.26), 1.3, length)  # gorguera del pecho
    return col.astype(np.float32), white.astype(np.float32), length.astype(np.float32)


# ------------------------------------------------------------------ materiales del gato
def mat_piel():
    m = bpy.data.materials.new("Gato_piel")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    at = n.new("ShaderNodeAttribute"); at.attribute_name = "pelaje"
    l.new(at.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    b.inputs["Sheen Weight"].default_value = 0.8
    b.inputs["Sheen Roughness"].default_value = 0.45
    b.inputs["Subsurface Weight"].default_value = 0.05
    nz = n.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 900
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.25
    l.new(nz.outputs["Fac"], bump.inputs["Height"]); l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_pelo():
    m = bpy.data.materials.new("Gato_pelo")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    n.remove(n.get("Principled BSDF"))
    out = n.get("Material Output")
    hb = n.new("ShaderNodeBsdfHairPrincipled")
    hb.parametrization = 'COLOR'
    at = n.new("ShaderNodeAttribute"); at.attribute_name = "pelaje"
    # aclarar un poco en las puntas (Hair Info: Intercept)
    hi = n.new("ShaderNodeHairInfo")
    gam = n.new("ShaderNodeGamma"); gam.inputs["Gamma"].default_value = 1.55
    l.new(at.outputs["Color"], gam.inputs["Color"])
    mix = n.new("ShaderNodeMix"); mix.data_type = 'RGBA'; mix.blend_type = 'SCREEN'
    mix.inputs["B"].default_value = (0.12, 0.09, 0.06, 1)
    mr = n.new("ShaderNodeMath"); mr.operation = 'MULTIPLY'; mr.inputs[1].default_value = 0.3
    l.new(hi.outputs["Intercept"], mr.inputs[0])
    l.new(mr.outputs[0], mix.inputs["Factor"])
    l.new(gam.outputs["Color"], mix.inputs["A"])
    l.new(mix.outputs["Result"], hb.inputs["Color"])
    hb.inputs["Roughness"].default_value = 0.32
    hb.inputs["Radial Roughness"].default_value = 0.6
    hb.inputs["Coat"].default_value = 0.15
    l.new(hb.outputs[0], out.inputs["Surface"])
    return m


def mat_ojo():
    m = bpy.data.materials.new("Gato_ojo")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Object"], sep.inputs["Vector"])
    # el eje +X local del ojo mira hacia delante; pupila vertical (rendija ovalada)
    # dist radial en el plano YZ escalado
    py = n.new("ShaderNodeMath"); py.operation = 'MULTIPLY'; py.inputs[1].default_value = 1.0 / EYE_R
    pz = n.new("ShaderNodeMath"); pz.operation = 'MULTIPLY'; pz.inputs[1].default_value = 1.0 / EYE_R
    l.new(sep.outputs["Y"], py.inputs[0]); l.new(sep.outputs["Z"], pz.inputs[0])
    comb = n.new("ShaderNodeCombineXYZ")
    l.new(py.outputs[0], comb.inputs["X"]); l.new(pz.outputs[0], comb.inputs["Y"])
    ln = n.new("ShaderNodeVectorMath"); ln.operation = 'LENGTH'
    l.new(comb.outputs[0], ln.inputs[0])
    # pupila: elipse estrecha
    comb2 = n.new("ShaderNodeCombineXYZ")
    py2 = n.new("ShaderNodeMath"); py2.operation = 'MULTIPLY'; py2.inputs[1].default_value = 1.0 / (EYE_R * 0.28)
    pz2 = n.new("ShaderNodeMath"); pz2.operation = 'MULTIPLY'; pz2.inputs[1].default_value = 1.0 / (EYE_R * 0.8)
    l.new(sep.outputs["Y"], py2.inputs[0]); l.new(sep.outputs["Z"], pz2.inputs[0])
    l.new(py2.outputs[0], comb2.inputs["X"]); l.new(pz2.outputs[0], comb2.inputs["Y"])
    ln2 = n.new("ShaderNodeVectorMath"); ln2.operation = 'LENGTH'
    l.new(comb2.outputs[0], ln2.inputs[0])
    ramp = n.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (0.75, 0.48, 0.06, 1)
    cr.elements[1].position = 0.75; cr.elements[1].color = (0.42, 0.33, 0.04, 1)
    e = cr.elements.new(0.86); e.color = (0.08, 0.05, 0.01, 1)
    l.new(ln.outputs["Value"], ramp.inputs["Fac"])
    pup = n.new("ShaderNodeMath"); pup.operation = 'LESS_THAN'; pup.inputs[1].default_value = 1.0
    l.new(ln2.outputs["Value"], pup.inputs[0])
    mix = n.new("ShaderNodeMix"); mix.data_type = 'RGBA'
    mix.inputs["B"].default_value = (0.004, 0.003, 0.002, 1)
    l.new(pup.outputs[0], mix.inputs["Factor"])
    l.new(ramp.outputs["Color"], mix.inputs["A"])
    l.new(mix.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.0
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.0
    b.inputs["Specular IOR Level"].default_value = 0.8
    return m


# ------------------------------------------------------------------ construcción
class Gato:
    def __init__(self, name="Gato", hair=True, hair_children=14):
        self.name = name
        verts, faces, parts = build_mesh_arrays()
        self.parts = parts
        names, W = compute_weights(verts, faces, parts)
        col, white, length = coat_colors(verts, parts)
        # ---------- malla
        me = bpy.data.meshes.new(name + "_malla")
        me.from_pydata(verts.tolist(), [], faces.tolist())
        me.update()
        ob = bpy.data.objects.new(name + "_cuerpo", me)
        bpy.context.scene.collection.objects.link(ob)
        for p in me.polygons:
            p.use_smooth = True
        # color de vértice tipo byte por esquina: Cycles lo transmite también al pelo de partículas
        attr = me.color_attributes.new("pelaje", 'BYTE_COLOR', 'CORNER')
        rgba = np.concatenate([col, np.ones((len(col), 1), np.float32)], 1)
        loop_v = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", loop_v)
        attr.data.foreach_set("color", rgba[loop_v].ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.find("pelaje")
        me.materials.append(mat_piel())
        self.body = ob
        # ---------- esqueleto
        arm = bpy.data.armatures.new(name + "_esqueleto")
        rig = bpy.data.objects.new(name, arm)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for bn, hd, tl, par, deform in bone_defs():
            eb = arm.edit_bones.new(bn)
            eb.head = hd
            eb.tail = tl
            eb.use_deform = deform
            eb.roll = 0.0
            if par:
                eb.parent = arm.edit_bones[par]
                eb.use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')
        self.rig = rig
        ob.parent = rig
        for i, bn in enumerate(names):
            vg = ob.vertex_groups.new(name=bn)
            nz = np.nonzero(W[:, i] > 1e-4)[0]
            for vi in nz:
                vg.add([int(vi)], float(W[vi, i]), 'REPLACE')
        md = ob.modifiers.new("Esqueleto", 'ARMATURE')
        md.object = rig
        md.use_deform_preserve_volume = True
        # grupos para el pelo
        vg_len = ob.vertex_groups.new(name="pelo_longitud")
        vg_den = ob.vertex_groups.new(name="pelo_densidad")
        # densidad: sin pelo dentro de las cuencas de los ojos y en la nariz
        dens = np.ones(len(verts))
        for sg in (1, -1):
            c = H + EYE_OFF * np.array([1, sg, 1])
            dens *= np.clip((np.linalg.norm(verts - c, axis=1) - EYE_R - 0.0005) / 0.003, 0, 1)
        nose = H + np.array([0.058, 0, -0.004])
        dens *= np.clip((np.linalg.norm(verts - nose, axis=1) - 0.006) / 0.003, 0, 1)
        for vi in range(len(verts)):
            vg_len.add([vi], float(np.clip(length[vi] / 1.3, 0, 1)), 'REPLACE')
            vg_den.add([vi], float(dens[vi]), 'REPLACE')
        self.verts = verts
        # ---------- nariz
        self._nose(nose)
        # ---------- ojos y párpados
        self._eyes()
        # ---------- orejas
        self._ears()
        # ---------- interior de la boca (visible al masticar)
        self._mouth()
        # ---------- pelo
        if hair:
            self._hair(hair_children)
        # ---------- IK de las patas y de la cabeza
        self._ik()
        self._look()
        # ---------- respiración: tecla de forma que expande la caja torácica
        sk0 = ob.shape_key_add(name="Basis", from_mix=False)
        sk = ob.shape_key_add(name="respirar", from_mix=False)
        rib = np.array([0.04, 0, 0.2])
        dd = (verts - rib) / np.array([0.16, 0.09, 0.1])
        wr = np.clip(1 - np.linalg.norm(dd, axis=1), 0, 1) ** 1.5
        ob.data.update()
        nrm = np.empty(len(verts) * 3, np.float32)
        ob.data.vertices.foreach_get("normal", nrm)
        nrm = nrm.reshape(-1, 3)
        co = verts + nrm * (wr[:, None] * 0.0035)
        sk.data.foreach_set("co", co.astype(np.float32).ravel())
        self.breath = sk

    # ----------------------------------------------------------
    def _parent_bone(self, ob, bone):
        ob.parent = self.rig
        ob.parent_type = 'BONE'
        ob.parent_bone = bone
        b = self.rig.data.bones[bone]
        # parent_bone usa la cola del hueso como origen: compensar
        ob.matrix_parent_inverse = (self.rig.matrix_world @ Matrix.Translation(b.tail_local) @
                                    b.matrix_local.to_3x3().to_4x4()).inverted() @ Matrix()

    def _nose(self, pos):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0068, segments=24, ring_count=12, location=tuple(pos))
        o = bpy.context.active_object
        o.name = self.name + "_nariz"
        o.scale = (0.7, 1.0, 0.65)
        m = bpy.data.materials.new("Gato_nariz")
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (0.55, 0.2, 0.18, 1)
        b.inputs["Roughness"].default_value = 0.35
        o.data.materials.append(m)
        for p in o.data.polygons:
            p.use_smooth = True
        self._parent_bone(o, "cabeza")
        self.nose = o

    def _eyes(self):
        em = mat_ojo()
        lid_m = bpy.data.materials.new("Gato_parpado")
        lid_m.use_nodes = True
        bb = lid_m.node_tree.nodes.get("Principled BSDF")
        bb.inputs["Base Color"].default_value = (0.42, 0.13, 0.03, 1)
        bb.inputs["Roughness"].default_value = 0.8
        bb.inputs["Sheen Weight"].default_value = 1.0
        self.eyes, self.lids = [], []
        for s, sg in (("L", 1), ("R", -1)):
            c = H + EYE_OFF * np.array([1, sg, 1])
            bpy.ops.mesh.primitive_uv_sphere_add(radius=EYE_R, segments=48, ring_count=24, location=tuple(c))
            e = bpy.context.active_object
            e.name = f"{self.name}_ojo_{s}"
            e.data.materials.append(em)
            for p in e.data.polygons:
                p.use_smooth = True
            # mirar hacia delante y ligeramente hacia fuera
            e.rotation_euler = Euler((0, 0, math.radians(14) * sg))
            self._parent_bone(e, "cabeza")
            self.eyes.append(e)
            # párpado superior: casquete esférico que baja al parpadear
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=EYE_R * 1.13)
            # conservar media esfera superior
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -1e-5], context='VERTS')
            me = bpy.data.meshes.new(f"parpado_{s}")
            bm.to_mesh(me); bm.free()
            lid = bpy.data.objects.new(f"{self.name}_parpado_{s}", me)
            bpy.context.scene.collection.objects.link(lid)
            lid.data.materials.append(lid_m)
            for p in lid.data.polygons:
                p.use_smooth = True
            sol = lid.modifiers.new("s", 'SOLIDIFY'); sol.thickness = 0.0012
            lid.location = tuple(c)
            lid.rotation_mode = 'XYZ'
            lid.rotation_euler = Euler((0, math.radians(-60), math.radians(14) * sg))   # abierto
            self._parent_bone(lid, "cabeza")
            self.lids.append(lid)

    def _ears(self):
        m = bpy.data.materials.new("Gato_oreja")
        m.use_nodes = True
        n, l = m.node_tree.nodes, m.node_tree.links
        b = n.get("Principled BSDF")
        # cara interior rosada / exterior naranja según normal local
        geo = n.new("ShaderNodeNewGeometry")
        tc = n.new("ShaderNodeTexCoord")
        sep = n.new("ShaderNodeSeparateXYZ")
        l.new(tc.outputs["Object"], sep.inputs["Vector"])
        gt = n.new("ShaderNodeMath"); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = 0.0
        l.new(sep.outputs["X"], gt.inputs[0])
        mix = n.new("ShaderNodeMix"); mix.data_type = 'RGBA'
        mix.inputs["A"].default_value = (0.55, 0.17, 0.04, 1)
        mix.inputs["B"].default_value = (0.66, 0.36, 0.36, 1)
        l.new(gt.outputs[0], mix.inputs["Factor"])
        l.new(mix.outputs["Result"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.9
        b.inputs["Sheen Weight"].default_value = 0.0
        b.inputs["Sheen Tint"].default_value = (1.0, 0.75, 0.55, 1)
        nzo = n.new("ShaderNodeTexNoise"); nzo.inputs["Scale"].default_value = 2500; nzo.inputs["Detail"].default_value = 6
        bmp = n.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.6
        l.new(nzo.outputs["Fac"], bmp.inputs["Height"]); l.new(bmp.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Subsurface Weight"].default_value = 0.15
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.0012, 0.0010)
        self.ears = []
        for s, sg in (("L", 1), ("R", -1)):
            bm = bmesh.new()
            # pirámide triangular hueca (oreja): base en el cráneo, punta arriba
            nu, nv = 18, 12
            rows = []
            for j in range(nv + 1):
                t = j / nv
                row = []
                for i in range(nu + 1):
                    u = i / nu
                    a = math.pi * (0.15 + 0.7 * u)        # arco abierto hacia delante (+X)
                    w = 0.025 * (1 - t) ** 1.05
                    d = 0.015 * (1 - t) ** 1.1
                    xx = -d * math.sin(a) + 0.004
                    yy = w * math.cos(a)
                    zz = 0.048 * t
                    row.append(bm.verts.new((xx, yy, zz)))
                rows.append(row)
            for j in range(nv):
                for i in range(nu):
                    bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
            me = bpy.data.meshes.new(f"oreja_{s}")
            bm.to_mesh(me); bm.free()
            ear = bpy.data.objects.new(f"{self.name}_oreja_{s}", me)
            bpy.context.scene.collection.objects.link(ear)
            ear.data.materials.append(m)
            for p in ear.data.polygons:
                p.use_smooth = True
            so = ear.modifiers.new("s", 'SOLIDIFY'); so.thickness = 0.0022; so.offset = 0
            sb = ear.modifiers.new("sub", 'SUBSURF'); sb.levels = 1; sb.render_levels = 2
            # colocar en el hueso de la oreja (en reposo)
            base = H + np.array([0.004, 0.028 * sg, 0.028])
            ear.location = tuple(base)
            ear.rotation_euler = Euler((math.radians(-18) * sg, math.radians(-8), math.radians(-12) * sg))
            bpy.context.view_layer.update()
            mw = ear.matrix_world.copy()
            ear.parent = self.rig
            ear.parent_type = 'BONE'
            ear.parent_bone = "oreja_" + s
            bpy.context.view_layer.update()
            ear.matrix_world = mw
            self.ears.append(ear)
            # pelo corto en la cara exterior de la oreja
            hm = ear.modifiers.new("Pelo", 'PARTICLE_SYSTEM')
            es = hm.particle_system.settings
            es.type = 'HAIR'; es.use_advanced_hair = True
            es.count = 3400; es.emit_from = 'FACE'; es.use_even_distribution = True
            es.normal_factor = 0.0042; es.object_align_factor = (0.0, 0.0, 0.0030)
            es.child_type = 'INTERPOLATED'; es.rendered_child_count = 8; es.child_percent = 2
            es.root_radius = 1.0; es.tip_radius = 0.0; es.radius_scale = 0.0002; es.use_close_tip = True
            es.roughness_endpoint = 0.0008
            if "Gato_pelo_oreja" not in bpy.data.materials:
                mo = bpy.data.materials.new("Gato_pelo_oreja"); mo.use_nodes = True
                nn = mo.node_tree.nodes; nn.remove(nn.get("Principled BSDF"))
                hb = nn.new("ShaderNodeBsdfHairPrincipled"); hb.parametrization = 'COLOR'
                # mismo tono que el pelaje naranja del cuerpo (0.62, 0.20, 0.045 con gamma 1.55)
                hb.inputs["Color"].default_value = (0.56, 0.12, 0.016, 1); hb.inputs["Roughness"].default_value = 0.32
                hb.inputs["Radial Roughness"].default_value = 0.6; hb.inputs["Coat"].default_value = 0.15
                mo.node_tree.links.new(hb.outputs[0], nn.get("Material Output").inputs["Surface"])
            ear.data.materials.append(bpy.data.materials["Gato_pelo_oreja"])
            es.material = 2

    def _mouth(self):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012, segments=24, ring_count=12,
                                             location=tuple(H + (0.03, 0, -0.026)))
        o = bpy.context.active_object
        o.name = self.name + "_boca"
        o.scale = (1.4, 0.9, 0.35)
        m = bpy.data.materials.new("Gato_boca")
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (0.25, 0.05, 0.05, 1)
        b.inputs["Roughness"].default_value = 0.4
        o.data.materials.append(m)
        self._parent_bone(o, "cabeza")

    def _hair(self, children):
        ob = self.body
        md = ob.modifiers.new("Pelo", 'PARTICLE_SYSTEM')
        ps = md.particle_system
        st = ps.settings
        st.type = 'HAIR'
        st.use_advanced_hair = True
        st.count = 12000
        st.hair_length = 0.016
        st.emit_from = 'FACE'
        st.use_emit_random = True
        st.use_even_distribution = True
        # en modo avanzado la longitud del pelo = velocidad de emisión (m)
        # componente normal > componente de peinado: el pelo siempre sale hacia fuera
        # (también en la frente y el pecho, que miran hacia +X)
        st.normal_factor = 0.0060
        st.object_align_factor = (-0.0040, 0.0, -0.0013)
        st.factor_random = 0.0009
        st.child_type = 'INTERPOLATED'
        st.child_percent = 4
        st.rendered_child_count = children
        st.child_length = 1.0
        st.child_length_threshold = 0.2
        st.clump_factor = 0.32
        st.clump_shape = 0.2
        st.roughness_1 = 0.0012
        st.roughness_1_size = 1.0
        st.roughness_endpoint = 0.0015
        st.roughness_end_shape = 1.0
        st.root_radius = 1.0
        st.tip_radius = 0.0
        st.radius_scale = 0.00022
        st.use_close_tip = True
        st.hair_step = 4
        st.render_step = 3
        st.display_step = 2
        ps.vertex_group_length = "pelo_longitud"
        ps.vertex_group_density = "pelo_densidad"
        ob.data.materials.append(mat_pelo())
        st.material = len(ob.data.materials)
        st.material_slot = "Gato_pelo"
        self.hair = ps

    def _empty(self, nm, loc, size=0.015):
        e = bpy.data.objects.new(f"{self.name}_{nm}", None)
        bpy.context.scene.collection.objects.link(e)
        e.empty_display_size = size
        e.location = loc
        return e

    def _ik(self):
        """Objetivos (vacíos en coordenadas de mundo) para las cuatro patas.

        Delanteras: IK de 2 huesos (brazo+antebrazo) hacia la muñeca; la mano apunta a la punta.
        Traseras: IK de 2 huesos (muslo+pierna) hacia el corvejón; metatarso -> tobillo; pie -> punta.
        """
        rig = self.rig
        mw = rig.matrix_world
        bones = rig.data.bones
        T = {}
        for s in "LR":
            T["muneca_" + s] = self._empty("IK_muneca_" + s, mw @ bones["mano_" + s].head_local)
            T["dedos_d_" + s] = self._empty("IK_dedos_del_" + s, mw @ bones["mano_" + s].tail_local)
            T["corvejon_" + s] = self._empty("IK_corvejon_" + s, mw @ bones["metatarso_" + s].head_local)
            T["tobillo_" + s] = self._empty("IK_tobillo_" + s, mw @ bones["pie_" + s].head_local)
            T["dedos_t_" + s] = self._empty("IK_dedos_tras_" + s, mw @ bones["pie_" + s].tail_local)
            for nm, chain, tgt, off in (("polo_d_" + s, "antebrazo_" + s, "muneca_" + s, (-0.3, 0, 0.05)),
                                        ("polo_t_" + s, "pierna_" + s, "corvejon_" + s, (0.3, 0, 0.05))):
                b = bones[chain]
                pole = self._empty(nm, mw @ (b.head_local + Vector(off)))
                pole.parent = rig
                pole.matrix_parent_inverse = mw.inverted()
                T[nm] = pole
                c = rig.pose.bones[chain].constraints.new('IK')
                c.target = T[tgt]
                c.pole_target = pole
                c.pole_angle = math.radians(self.POLE_ANGLE)
                c.chain_count = 2
                c.use_tail = True
            c = rig.pose.bones["mano_" + s].constraints.new('DAMPED_TRACK'); c.target = T["dedos_d_" + s]
            c = rig.pose.bones["metatarso_" + s].constraints.new('DAMPED_TRACK'); c.target = T["tobillo_" + s]
            c = rig.pose.bones["pie_" + s].constraints.new('DAMPED_TRACK'); c.target = T["dedos_t_" + s]
        self.targets = T

    POLE_ANGLE = -90

    def _look(self):
        """IK de cuello+cabeza hacia un objetivo de mirada (la punta del hocico apunta a él)."""
        rig = self.rig
        tip = rig.matrix_world @ rig.data.bones["cabeza"].tail_local
        self.look = self._empty("mirada", tip, 0.02)
        c = rig.pose.bones["cabeza"].constraints.new('IK')
        c.target = self.look
        c.chain_count = 2
        c.use_tail = True
        c.use_stretch = False
        self.look_ik = c
        # orientación fina de la cabeza (giro lateral / inclinación) sobre la IK
        for bn in ("cuello", "cabeza", "pecho", "lumbar", "cadera", "mandibula", "oreja_L", "oreja_R") + \
                tuple(f"cola{i}" for i in range(8)):
            rig.pose.bones[bn].rotation_mode = 'XYZ' 
