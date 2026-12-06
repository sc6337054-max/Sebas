"""Construcción procedural de la escena (habitación, alfombrilla ZEAVOLA, comederos, croquetas).

Todo se genera por código con Blender (bpy) para que el proyecto sea 100 % editable y
reproducible sin recursos de terceros.

Unidades: metros. Suelo en z = 0. La cámara "frontal" mira hacia +Y.
La ventana está en la pared izquierda (x negativa): la luz del sol entra desde la izquierda.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector, Matrix, Euler

# ---------------------------------------------------------------- producto
MAT_LARGO = 0.50      # 50 cm (eje X)
MAT_ANCHO = 0.30      # 30 cm (eje Y)
MAT_RADIO = 0.03      # esquinas redondeadas
MAT_GROSOR = 0.004
CUADRO = 0.05         # cuadros de 5 cm -> 10 x 6
VERDE = (0.085, 0.25, 0.10, 1.0)      # lineal (≈ #528A59 sRGB)
CREMA = (0.80, 0.75, 0.60, 1.0)       # lineal (≈ #E7E0CB sRGB)

BOWL_X = (-0.12, 0.12)  # posiciones de los comederos sobre la alfombrilla
BOWL_R = 0.075


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.render.resolution_x = 1080
    sc.render.resolution_y = 1920
    sc.render.resolution_percentage = 100
    sc.render.fps = 30
    sc.cycles.samples = 48
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.blur_glossy = 1.0
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Punchy'
    sc.view_settings.exposure = 0.0
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.film_transparent = False
    return sc


# ---------------------------------------------------------------- utilidades
def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links


def bsdf_of(nodes):
    return nodes.get("Principled BSDF")


def link_obj(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_from_bmesh(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    return link_obj(ob)


def smooth(ob):
    for p in ob.data.polygons:
        p.use_smooth = True


# ---------------------------------------------------------------- materiales
def mat_madera():
    m, n, l = new_mat("Madera_clara")
    b = bsdf_of(n)
    tc = n.new("ShaderNodeTexCoord")
    mp = n.new("ShaderNodeMapping")
    l.new(tc.outputs["Object"], mp.inputs["Vector"])
    # tablas: brick texture (tablas de 12 cm x 90 cm aprox.)
    br = n.new("ShaderNodeTexBrick")
    br.offset = 0.37
    br.offset_frequency = 1
    br.squash = 1.0
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = 0.9
    br.inputs["Row Height"].default_value = 0.125
    br.inputs["Mortar Size"].default_value = 0.0012
    br.inputs["Mortar Smooth"].default_value = 0.3
    br.inputs["Bias"].default_value = 0.0
    br.inputs["Color1"].default_value = (1, 1, 1, 1)
    br.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1)
    br.inputs["Mortar"].default_value = (0, 0, 0, 1)
    l.new(mp.outputs["Vector"], br.inputs["Vector"])
    # veta: ruido estirado
    mp2 = n.new("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (2.0, 60.0, 2.0)
    l.new(tc.outputs["Object"], mp2.inputs["Vector"])
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 8
    nz.inputs["Distortion"].default_value = 1.2
    l.new(mp2.outputs["Vector"], nz.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.33, 0.20, 0.10, 1)
    ramp.color_ramp.elements[1].color = (0.55, 0.38, 0.22, 1)
    l.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    # variación por tabla
    hsv = n.new("ShaderNodeHueSaturation")
    l.new(ramp.outputs["Color"], hsv.inputs["Color"])
    mix_v = n.new("ShaderNodeMath"); mix_v.operation = 'MULTIPLY_ADD'
    mix_v.inputs[1].default_value = 0.25
    mix_v.inputs[2].default_value = 0.85
    l.new(br.outputs["Fac"], mix_v.inputs[0])
    l.new(mix_v.outputs[0], hsv.inputs["Value"])
    # juntas (mortero) más oscuras
    mortar = n.new("ShaderNodeMix"); mortar.data_type = 'RGBA'
    mortar.inputs["B"].default_value = (0.18, 0.11, 0.06, 1)
    l.new(hsv.outputs["Color"], mortar.inputs["A"])
    # br.outputs["Fac"] es el patrón; el mortero se obtiene del color: usamos un segundo brick
    br2 = n.new("ShaderNodeTexBrick")
    for k in ("Scale", "Brick Width", "Row Height", "Mortar Size", "Mortar Smooth", "Bias"):
        br2.inputs[k].default_value = br.inputs[k].default_value
    br2.offset = br.offset
    br2.offset_frequency = 1
    br2.inputs["Color1"].default_value = (0, 0, 0, 1)
    br2.inputs["Color2"].default_value = (0, 0, 0, 1)
    br2.inputs["Mortar"].default_value = (1, 1, 1, 1)
    l.new(mp.outputs["Vector"], br2.inputs["Vector"])
    l.new(br2.outputs["Color"], mortar.inputs["Factor"])
    l.new(mortar.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.32
    b.inputs["Coat Weight"].default_value = 0.25
    b.inputs["Coat Roughness"].default_value = 0.18
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.002
    inv = n.new("ShaderNodeInvert")
    l.new(br2.outputs["Color"], inv.inputs["Color"])
    l.new(inv.outputs["Color"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], b.inputs["Normal"])
    # semilla de color por tabla
    ramp2 = n.new("ShaderNodeMath"); ramp2.operation = 'ADD'
    return m


def mat_simple(name, color, rough=0.8, **kw):
    m, n, l = new_mat(name)
    b = bsdf_of(n)
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m


def mat_pared():
    m, n, l = new_mat("Pared_blanca_calida")
    b = bsdf_of(n)
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 180.0
    nz.inputs["Detail"].default_value = 4
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    l.new(nz.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = (0.80, 0.74, 0.65, 1)
    b.inputs["Roughness"].default_value = 0.92
    return m


def mat_acero():
    m, n, l = new_mat("Acero_inoxidable")
    b = bsdf_of(n)
    b.inputs["Base Color"].default_value = (0.82, 0.82, 0.83, 1)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.16
    b.inputs["Anisotropic"].default_value = 0.5
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 40.0
    rr = n.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.12
    rr.inputs["To Max"].default_value = 0.22
    l.new(nz.outputs["Fac"], rr.inputs["Value"])
    l.new(rr.outputs["Result"], b.inputs["Roughness"])
    return m


def mat_alfombrilla():
    """Patrón de cuadros alternos verde / crema, cuadro de 5 cm, en coordenadas de objeto."""
    m, n, l = new_mat("ZEAVOLA_cuadros")
    b = bsdf_of(n)
    tc = n.new("ShaderNodeTexCoord")
    sep = n.new("ShaderNodeSeparateXYZ")
    l.new(tc.outputs["Object"], sep.inputs["Vector"])

    def cell(axis_out, half):
        add = n.new("ShaderNodeMath"); add.operation = 'ADD'
        add.inputs[1].default_value = half
        l.new(axis_out, add.inputs[0])
        div = n.new("ShaderNodeMath"); div.operation = 'DIVIDE'
        div.inputs[1].default_value = CUADRO
        l.new(add.outputs[0], div.inputs[0])
        fl = n.new("ShaderNodeMath"); fl.operation = 'FLOOR'
        l.new(div.outputs[0], fl.inputs[0])
        return fl
    cx = cell(sep.outputs["X"], MAT_LARGO / 2)
    cy = cell(sep.outputs["Y"], MAT_ANCHO / 2)
    s = n.new("ShaderNodeMath"); s.operation = 'ADD'
    l.new(cx.outputs[0], s.inputs[0]); l.new(cy.outputs[0], s.inputs[1])
    mod = n.new("ShaderNodeMath"); mod.operation = 'FLOORED_MODULO'
    mod.inputs[1].default_value = 2.0
    l.new(s.outputs[0], mod.inputs[0])
    mix = n.new("ShaderNodeMix"); mix.data_type = 'RGBA'
    mix.inputs["A"].default_value = VERDE
    mix.inputs["B"].default_value = CREMA
    l.new(mod.outputs[0], mix.inputs["Factor"])
    # leve variación (sin inventar textura): microruido de color casi imperceptible
    l.new(mix.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.62
    b.inputs["Sheen Weight"].default_value = 0.15
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 900.0
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    l.new(nz.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_croqueta():
    m, n, l = new_mat("Croqueta")
    b = bsdf_of(n)
    nz = n.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 400.0
    nz.inputs["Detail"].default_value = 6
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.12, 0.05, 0.018, 1)
    ramp.color_ramp.elements[1].color = (0.30, 0.15, 0.06, 1)
    l.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    l.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.55
    bump = n.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.0006
    l.new(nz.outputs["Fac"], bump.inputs["Height"])
    l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_cortina():
    m, n, l = new_mat("Cortina_blanca")
    b = bsdf_of(n)
    b.inputs["Base Color"].default_value = (0.92, 0.91, 0.88, 1)
    b.inputs["Roughness"].default_value = 0.9
    b.inputs["Sheen Weight"].default_value = 0.4
    b.inputs["Transmission Weight"].default_value = 0.0
    tr = n.new("ShaderNodeBsdfTranslucent")
    tr.inputs["Color"].default_value = (0.95, 0.93, 0.88, 1)
    mix = n.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.45
    out = n.get("Material Output")
    l.new(b.outputs[0], mix.inputs[1])
    l.new(tr.outputs[0], mix.inputs[2])
    l.new(mix.outputs[0], out.inputs["Surface"])
    return m


# ---------------------------------------------------------------- geometría
def box(name, size, loc, mat=None, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    ob = mesh_from_bmesh(name, bm)
    ob.location = loc
    if mat:
        ob.data.materials.append(mat)
    if bevel > 0:
        md = ob.modifiers.new("bev", 'BEVEL')
        md.width = bevel
        md.segments = 3
    return ob


def build_room():
    floor_m = mat_madera()
    wall_m = mat_pared()
    trim_m = mat_simple("Zocalo", (0.85, 0.83, 0.79, 1), 0.5)
    # suelo
    ob = box("Suelo", (6, 6, 0.02), (0.6, 1.0, -0.01), floor_m)
    # pared del fondo (y = 1.6)
    box("Pared_fondo", (6, 0.1, 3.0), (0.6, 1.65, 1.5), wall_m)
    box("Zocalo_fondo", (6, 0.012, 0.08), (0.6, 1.594, 0.04), trim_m, 0.002)
    # pared derecha (lejos)
    box("Pared_derecha", (0.1, 6, 3.0), (2.6, 1.0, 1.5), wall_m)
    # pared izquierda con hueco de ventana (x = -1.2); hueco y in [-0.6, 1.0], z in [0.45, 2.3]
    X = -1.25
    wy0, wy1, wz0, wz1 = -0.7, 1.1, 0.42, 2.35
    box("PI_abajo", (0.1, 6, wz0), (X, 1.0, wz0 / 2), wall_m)
    box("PI_arriba", (0.1, 6, 3.0 - wz1), (X, 1.0, (3.0 + wz1) / 2), wall_m)
    box("PI_izq", (0.1, (wy0 - (-2.0)), wz1 - wz0), (X, (wy0 + -2.0) / 2, (wz0 + wz1) / 2), wall_m)
    box("PI_der", (0.1, 4.0 - wy1, wz1 - wz0), (X, (wy1 + 4.0) / 2, (wz0 + wz1) / 2), wall_m)
    # marco de la ventana
    fr = mat_simple("Marco", (0.86, 0.85, 0.82, 1), 0.4)
    box("Marco_inf", (0.16, wy1 - wy0, 0.04), (X, (wy0 + wy1) / 2, wz0), fr, 0.004)
    box("Marco_sup", (0.16, wy1 - wy0, 0.04), (X, (wy0 + wy1) / 2, wz1), fr, 0.004)
    box("Marco_c", (0.08, 0.04, wz1 - wz0), (X, (wy0 + wy1) / 2, (wz0 + wz1) / 2), fr, 0.004)
    # exterior luminoso (emisión suave) visto a través de la ventana
    sky, n, l = new_mat("Exterior")
    out = n.get("Material Output")
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.85, 0.92, 1.0, 1)
    em.inputs["Strength"].default_value = 6.0
    lp = n.new("ShaderNodeLightPath")
    mixs = n.new("ShaderNodeMixShader")
    tr = n.new("ShaderNodeBsdfTransparent")
    # sólo visible para la cámara; la iluminación la aportan las luces
    l.new(lp.outputs["Is Camera Ray"], mixs.inputs[0])
    l.new(tr.outputs[0], mixs.inputs[1])
    l.new(em.outputs[0], mixs.inputs[2])
    l.new(mixs.outputs[0], out.inputs["Surface"])
    ext = box("Exterior", (0.01, 8, 6), (X - 1.5, 0.5, 1.5), sky)
    ext.visible_shadow = False
    # cortinas onduladas a ambos lados de la ventana
    cm = mat_cortina()
    for nm, yc in (("Cortina_A", wy0 + 0.18), ("Cortina_B", wy1 - 0.18)):
        bm = bmesh.new()
        nu, nv = 60, 20
        W, H = 0.55, 2.55
        verts = []
        for j in range(nv + 1):
            row = []
            for i in range(nu + 1):
                u = i / nu
                yy = (u - 0.5) * W
                xx = 0.035 * math.sin(u * math.pi * 9) + 0.01 * math.sin(u * 37)
                zz = j / nv * H
                row.append(bm.verts.new((xx, yy, zz)))
            verts.append(row)
        for j in range(nv):
            for i in range(nu):
                bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
        ob = mesh_from_bmesh(nm, bm)
        ob.location = (X + 0.12, yc, 0.08)
        ob.data.materials.append(cm)
        smooth(ob)
        sol = ob.modifiers.new("sol", 'SOLIDIFY'); sol.thickness = 0.003
    # barra de cortina
    rod = mat_simple("Barra", (0.2, 0.2, 0.2, 1), 0.3, Metallic=1.0)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.012, depth=2.4, location=(X + 0.12, (wy0 + wy1) / 2, 2.62),
                                        rotation=(math.pi / 2, 0, 0))
    bpy.context.active_object.data.materials.append(rod)

    # decoración minimalista: macetero con planta (fondo), mueble bajo
    build_planta(Vector((-0.75, 1.3, 0)))
    mueble = mat_simple("Mueble_roble", (0.55, 0.40, 0.26, 1), 0.45)
    box("Aparador", (1.1, 0.4, 0.55), (1.25, 1.38, 0.30), mueble, 0.01)
    box("Aparador_patas", (1.0, 0.3, 0.05), (1.25, 1.38, 0.025), mat_simple("Patas", (0.08, 0.07, 0.06, 1), 0.5))
    jarron = mat_simple("Ceramica", (0.85, 0.82, 0.76, 1), 0.35)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, location=(1.0, 1.38, 0.66), segments=48, ring_count=24)
    o = bpy.context.active_object; o.scale = (1, 1, 1.25); o.data.materials.append(jarron); smooth(o)
    libros = mat_simple("Libros", (0.36, 0.42, 0.38, 1), 0.7)
    box("Libros", (0.22, 0.16, 0.06), (1.5, 1.38, 0.605), libros, 0.004)
    return ob


def build_planta(base):
    maceta = mat_simple("Maceta", (0.86, 0.84, 0.80, 1), 0.6)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.16, depth=0.38, location=base + Vector((0, 0, 0.19)), vertices=64)
    o = bpy.context.active_object; o.data.materials.append(maceta)
    hoja = mat_simple("Hoja", (0.06, 0.20, 0.06, 1), 0.45, **{"Subsurface Weight": 0.1})
    rnd = random.Random(7)
    for i in range(22):
        ang = rnd.uniform(0, 2 * math.pi)
        h = rnd.uniform(0.55, 1.15)
        tilt = rnd.uniform(0.15, 0.6)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, segments=16, ring_count=8,
                                             location=base + Vector((0, 0, 0.38)))
        lf = bpy.context.active_object
        lf.scale = (0.05, 0.5, 0.22)
        lf.data.materials.append(hoja)
        lf.rotation_euler = Euler((tilt, 0, ang))
        d = Vector((math.sin(ang) * tilt * 0.6, -math.cos(ang) * tilt * 0.6, h))
        lf.location = base + Vector((0, 0, 0.38)) + d * 0.55
        smooth(lf)


def build_alfombrilla():
    """Alfombrilla 50 x 30 cm, esquinas redondeadas. Origen en el centro, cara superior en z = grosor."""
    bm = bmesh.new()
    pts = []
    seg = 12
    hx, hy, r = MAT_LARGO / 2, MAT_ANCHO / 2, MAT_RADIO
    corners = [(hx - r, hy - r, 0), (-hx + r, hy - r, 90), (-hx + r, -hy + r, 180), (hx - r, -hy + r, 270)]
    for cx, cy, a0 in corners:
        for k in range(seg + 1):
            a = math.radians(a0 + 90 * k / seg)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    vs = [bm.verts.new((x, y, 0)) for x, y in pts]
    f = bm.faces.new(vs)
    bmesh.ops.triangle_fill  # noqa (relleno con ngon)
    res = bmesh.ops.extrude_face_region(bm, geom=[f])
    top = [e for e in res["geom"] if isinstance(e, bmesh.types.BMVert)]
    for v in top:
        v.co.z = MAT_GROSOR
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = mesh_from_bmesh("Alfombrilla_ZEAVOLA", bm)
    ob.data.materials.append(mat_alfombrilla())
    bev = ob.modifiers.new("bev", 'BEVEL')
    bev.width = 0.0015
    bev.segments = 3
    bev.limit_method = 'ANGLE'
    # subdivisión para poder doblar ligeramente durante la colocación
    return ob


def build_bowl(name, mat):
    """Comedero de acero: perfil girado."""
    prof = [(0.0, 0.003), (0.055, 0.003), (0.062, 0.0), (0.068, 0.0), (0.074, 0.006), (0.078, 0.042),
            (0.083, 0.050), (0.080, 0.052), (0.074, 0.046), (0.070, 0.012), (0.062, 0.008), (0.0, 0.008)]
    bm = bmesh.new()
    n = 96
    rings = []
    for k in range(n):
        a = 2 * math.pi * k / n
        rings.append([bm.verts.new((r * math.cos(a), r * math.sin(a), z)) for r, z in prof])
    for k in range(n):
        a, b = rings[k], rings[(k + 1) % n]
        for i in range(len(prof) - 1):
            try:
                bm.faces.new((a[i], b[i], b[i + 1], a[i + 1]))
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = mesh_from_bmesh(name, bm)
    ob.data.materials.append(mat)
    smooth(ob)
    sub = ob.modifiers.new("sub", 'SUBSURF'); sub.levels = 1; sub.render_levels = 2
    return ob


def build_kibble_proto():
    """Croqueta: disco redondeado irregular ~1 cm."""
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0062, segments=20, ring_count=10, location=(0, 0, -5))
    o = bpy.context.active_object
    o.name = "Croqueta_proto"
    o.scale = (1.0, 0.92, 0.62)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat_croqueta())
    smooth(o)
    o.hide_render = True
    o.hide_viewport = True
    return o


def kibble_instance(proto, name, loc, rot=(0, 0, 0), scale=1.0):
    ob = bpy.data.objects.new(name, proto.data)
    link_obj(ob)
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = (scale, scale, scale)
    return ob


def fill_bowl(proto, bowl, seed, n=70):
    """Pila de croquetas dentro del comedero (hijas del comedero)."""
    rnd = random.Random(seed)
    obs = []
    for i in range(n):
        r = 0.056 * math.sqrt(rnd.random())
        a = rnd.uniform(0, 2 * math.pi)
        mound = 0.018 * (1 - (r / 0.06) ** 2)
        z = 0.012 + mound + rnd.uniform(0, 0.008)
        ob = kibble_instance(proto, f"{bowl.name}_croq{i}", (r * math.cos(a), r * math.sin(a), z),
                             (rnd.uniform(-0.6, 0.6), rnd.uniform(-0.6, 0.6), rnd.uniform(0, 6.3)),
                             rnd.uniform(0.85, 1.15))
        ob.parent = bowl
        obs.append(ob)
    return obs


def lights():
    sc = bpy.context.scene
    world = bpy.data.worlds.new("Mundo")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.75, 0.82, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.08
    # sol entrando por la ventana (desde la izquierda)
    sun = bpy.data.lights.new("Sol", 'SUN')
    sun.energy = 3.2
    sun.angle = math.radians(3.0)
    sun.color = (1.0, 0.93, 0.83)
    so = bpy.data.objects.new("Sol", sun)
    link_obj(so)
    # dirección hacia el sol: desde la izquierda y algo por delante, elevación 33°
    el, az = math.radians(33), math.radians(18)
    to_sun = Vector((-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)))
    so.rotation_euler = (-to_sun).to_track_quat('-Z', 'Y').to_euler()
    # luz de cielo por la ventana (área grande en el hueco)
    sky = bpy.data.lights.new("Ventana_cielo", 'AREA')
    sky.shape = 'RECTANGLE'
    sky.size = 1.8
    sky.size_y = 1.9
    sky.energy = 260
    sky.color = (0.86, 0.92, 1.0)
    ko = bpy.data.objects.new("Ventana_cielo", sky)
    link_obj(ko)
    ko.location = (-1.32, 0.2, 1.38)
    ko.rotation_euler = Euler((0, math.radians(-90), 0))
    # relleno suave desde la cámara (rebote de la habitación)
    fill = bpy.data.lights.new("Relleno", 'AREA')
    fill.size = 3.0
    fill.energy = 45
    fill.color = (1.0, 0.95, 0.9)
    fo = bpy.data.objects.new("Relleno", fill)
    link_obj(fo)
    fo.location = (0.6, -2.4, 1.4)
    fo.rotation_euler = Euler((math.radians(70), 0, 0))
    fo.visible_glossy = False
    return so


def camera(name="Camara", lens=35):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    # sensor de formato completo girado en vertical (36 mm en el lado largo)
    cd.sensor_fit = 'VERTICAL'
    cd.sensor_height = 36.0
    cd.sensor_width = 24.0
    cd.clip_start = 0.01
    cd.clip_end = 50
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 2.8
    ob = bpy.data.objects.new(name, cd)
    link_obj(ob)
    bpy.context.scene.camera = ob
    return ob


def look_at(cam, eye, target, roll=0.0):
    eye = Vector(eye)
    target = Vector(target)
    d = (target - eye).normalized()
    q = d.to_track_quat('-Z', 'Y')
    cam.location = eye
    cam.rotation_mode = 'XYZ'
    e = q.to_euler()
    if roll:
        e.rotate_axis('Z', roll)
    cam.rotation_euler = e
    cam.data.dof.focus_distance = (target - eye).length
