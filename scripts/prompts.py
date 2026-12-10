"""Prompt templates. Wording is ours; the ideas follow references/规范.md."""

PALETTE = [
    ("bg", (0, 0, 0)),
    ("back_hair", (0, 51, 204)),
    ("front_hair", (0, 238, 255)),
    ("headwear", (255, 238, 0)),
    ("accessories", (255, 34, 34)),
    ("face", (255, 204, 153)),
    ("neck_chest", (255, 68, 170)),
    ("sleeves_outer", (0, 221, 68)),
    ("arms_hands", (255, 119, 0)),
    ("topwear", (221, 0, 238)),
    ("waist_belt", (221, 221, 221)),
    ("lower_garment", (119, 34, 255)),
]

PORTRAIT_RULES = (
    "Framing rules for a Live2D-ready character sheet: a single character, facing the viewer (at most a slight 15-degree turn), "
    "half-body from the top of the head to below the waist, centered, head width about one third of the canvas, "
    "fully transparent background (or pure white if transparency is impossible), both eyes fully visible and NOT covered by bangs, "
    "hands never covering the face or crossed over the chest, mouth closed (a gentle closed-mouth smile is fine), eyes open, "
    "clean anime / illustration style with crisp lineart and cel shading."
)


def normalize_from_image() -> str:
    return (
        "Redraw the character in Image 1 as a clean Live2D-ready anime character portrait. "
        "Keep the identity: hairstyle, hair color, eye color, outfit, colors and accessories must stay recognisable. "
        "If Image 1 is a real photo, convert the person into a polished 2D anime illustration while keeping those traits. "
        + PORTRAIT_RULES
        + " Output ONLY this single portrait image."
    )


def normalize_from_text(desc: str) -> str:
    return (
        "Design an original anime character and draw a clean Live2D-ready character portrait. Character description: "
        + desc.strip()
        + ". "
        + PORTRAIT_RULES
        + " Output ONLY this single portrait image."
    )


def normalize_from_design(desc: str, n_refs: int) -> str:
    ref = (f"The {n_refs} attached reference image(s) define the character's design. " if n_refs else "")
    return (
        ref + "Draw ONE clean Live2D-ready portrait of this character (never copy a reference's layout, text, multiple views or pose). "
        + desc.strip() + " " + PORTRAIT_RULES + " Output ONLY this single portrait image."
    )


def clay() -> str:
    return (
        "Render a pixel-aligned matte white clay sculpture of this character on a pure black #000000 background. "
        "Keep the EXACT silhouette, position, scale, hair locks and clothing folds. Remove all color, texture and ink lines; "
        "show only smooth light-gray 3D form with soft top-left key light and crisp ambient-occlusion shadows in every overlap "
        "(hair over forehead, chin over neck, sleeves over arms, clothes over back hair). Output ONLY this single clay image."
    )


def normals() -> str:
    return (
        "Produce a pixel-aligned camera-space surface normal map of this character on a pure black #000000 background. "
        "Keep the EXACT silhouette, position and scale. Standard encoding: R = X (left 0, right 255), G = Y (down 0, up 255), "
        "B = Z (facing camera 255); a flat camera-facing surface is RGB(128,128,255). Show rich curvature on face, hair locks "
        "and cloth folds. Output ONLY this single normal map."
    )


def metalness() -> str:
    return (
        "Produce a pixel-aligned grayscale metalness / specular map of this character on a pure black #000000 background. "
        "Keep the EXACT position and scale. White for metal and holographic ornaments and gems, mid gray for satin and glossy "
        "trims, dim gray for hair sheen, black for matte skin, matte cloth and background. Output ONLY this single map."
    )


def part_seg() -> str:
    legend = (
        "- Dark Blue #0033CC: ALL hair hanging BEHIND the head, neck, shoulders or body;\n"
        "- Bright Cyan #00EEFF: crown hair, bangs, hair buns, animal ears (cat ears etc.) and side locks strictly IN FRONT of the face and shoulders;\n"
        "- Yellow #FFEE00: headwear and hair ornaments (hairpins, hats, ribbons, horns);\n"
        "- Red #FF2222: jewelry and hanging accessories (earrings, necklace, choker, glasses);\n"
        "- Peach #FFCC99: face and ear skin including eyes, brows, nose and mouth;\n"
        "- Hot Pink #FF44AA: bare neck and exposed collarbone / chest / shoulder skin;\n"
        "- Green #00DD44: outer sleeves, jackets, coats, capes over the shoulders and arms;\n"
        "- Orange #FF7700: bare arms, fitted inner sleeves, gloves, hands and fingers;\n"
        "- Magenta #DD00EE: main upper garment, shirt, blouse, collar;\n"
        "- Light Gray #DDDDDD: waist belt, sash, corset;\n"
        "- Purple #7722FF: anything below the waist (skirt, pants, legs)."
    )
    return (
        "Produce a pixel-aligned semantic part map of this character on a pure black #000000 background. "
        "Keep the EXACT silhouette, position and scale - do not move, crop or resize anything. "
        "Fill every visible part with ONE flat solid color (no shading, no gradients, no outlines), using exactly this legend "
        "(skip categories that are not present):\n" + legend + "\nOutput ONLY this single flat color map."
    )


def depth() -> str:
    return (
        "Produce a pixel-aligned grayscale depth map of this character on a pure black #000000 background. "
        "Keep the EXACT silhouette, position and scale. Nearest surfaces (bangs, hands, front of clothes) are white, "
        "farthest surfaces (hair hanging behind the body) are dark gray #202020. Hair behind the neck or shoulders MUST be "
        "darker than the shoulders in front of it. Output ONLY this single grayscale depth map."
    )


SPLIT_HEADER = (
    "You are an expert Live2D rigger. Decompose Image 1 (the ORIGINAL artwork) into separate layers. "
    "Image 2 is a pixel-aligned color-coded part map of Image 1 and Image 3 is a pixel-aligned clay render showing 3D volume "
    "and overlap creases; use them ONLY as guides for which pixels belong to which part and what is in front.\n"
    "Rules:\n"
    "1. Every layer is a FULL-CANVAS RGBA image on a TRANSPARENT background, registered pixel-for-pixel with Image 1 "
    "(same framing, same scale, nothing moved).\n"
    "2. Keep Image 1's exact art style: colors, lineart weight, shading and texture. Do not brighten, restyle or add details.\n"
    "3. Where a part is hidden behind something in front of it, paint the hidden area so the part is complete "
    "(this lets the head turn and hair sway without holes).\n"
    "4. Output exactly the layers listed below as separate images, in this order (back to front).\n"
)


def split_prompt(body: str, layers: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"({i + 1}) {name}: {desc}" for i, (name, desc) in enumerate(layers))
    return SPLIT_HEADER + body + f"\nOutput {len(layers)} layer image(s):\n" + lines


OPEN_MOUTH = (
    "Edit ONLY the mouth of Image 1. Keep every other pixel (face outline, eyes, brows, nose, hair, accessories, skin shading, "
    "background) exactly where and how it is - no shift, no zoom, no restyling. Open the mouth into a natural mid-wide 'Ah' "
    "speaking shape: the upper lip stays on the original closed-mouth line and the lower lip drops. Paint the inside of the "
    "mouth in the same art style: a thin band of upper teeth, warm dark-rose interior, a hint of tongue. "
    "Output ONLY this single edited image with the same framing as Image 1."
)
