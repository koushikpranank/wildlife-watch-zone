"""Generate the paper's original figures from the manuscript's verified data."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .exhibits import CLIPS, FIG, M, MEDIA, PANELS

NAVY = "#1F4E79"
INK = "#1F2937"
TEAL = "#21766D"
LINE = "#97A9B9"
PALE = "#E8F0FE"
GREY = "#F0F3F5"
MINT = "#E2F1EC"
AMBER = "#8B591E"
WHITE = "#FFFFFF"

def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [
        Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / name,
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()

def canvas(height):
    img = Image.new("RGB", (1050, height), WHITE)
    return img, ImageDraw.Draw(img)

def label(d, x, y, s, size=35, fill=INK, bold=False, anchor="mm"):
    d.text((x, y), s, anchor=anchor, font=font(size, bold), fill=fill)

def node(d, bounds, title, sub="", fill=PALE):
    x0,y0,x1,y1=bounds
    d.rounded_rectangle(bounds, radius=12, fill=fill, outline=NAVY, width=3)
    mid=(x0+x1)//2
    label(d,mid,y0+29 if sub else (y0+y1)//2,title,35,bold=True)
    if sub:
        label(d,mid,y0+64,sub,29)

def arrow(d,x,y,t,fill=NAVY):
    d.line((x,y,x,t-13),fill=fill,width=5)
    d.polygon(((x,t),(x-10,t-17),(x+10,t-17)),fill=fill)

def save(img, name):
    img.save(FIG / name, dpi=(300,300), optimize=True)

def architecture():
    img,d=canvas(675)
    node(d,(78,15,972,93),"Webcam, authorized RTSP or replay")
    arrow(d,525,93,123)
    node(d,(78,123,972,207),"OpenCV and FFmpeg","Decode, retain newest frame and sample")
    arrow(d,525,207,238)
    node(d,(78,238,972,322),"COCO YOLOv8n and CPU ONNX Runtime","Optional detail crop or night supplement")
    d.line((525,322,525,345),fill=NAVY,width=5)
    d.line((249,345,801,345),fill=NAVY,width=5)
    arrow(d,249,345,377)
    arrow(d,801,345,377)
    node(d,(30,377,468,468),"Watch-zone presence","Group confirmation",fill=MINT)
    node(d,(582,377,1020,468),"Virtual fence exit","Track ID and polygon rule",fill=MINT)
    d.line((249,468,249,500,801,500,801,468),fill=NAVY,width=5)
    arrow(d,525,500,531)
    node(d,(78,531,972,617),"React dashboard and local evidence","Track, time, rule, JPEG, CSV and JSON Lines")
    label(d,525,649,"Offline photos and recordings use shared detection and annotation.",27)
    save(img,"architecture.png")

def exposure():
    img,d=canvas(475)
    starts=[cl[0] for cl in CLIPS]
    starts[3]="Badger family"
    vals=[float(cl[1]) for cl in CLIPS]
    left=374
    scale=9.0
    for i,(name,value) in enumerate(zip(starts,vals)):
        y=44+53*i
        label(d,350,y,name,29,anchor="rm")
        d.rounded_rectangle((left,y-16,int(left+value*scale),y+16),radius=6,
                            fill=TEAL if i<5 else LINE)
        label(d,left+value*scale+18,y,f"{value:g}",28,anchor="lm")
    label(d,660,433,"Recording duration (s)",35,bold=True)
    save(img,"exposure.png")


def dataset_examples():
    img, draw = canvas(680)
    cell_width, cell_height = 503, 285
    for index, panel in enumerate(PANELS):
        x = 15 + index % 2 * 517
        y = 8 + index // 2 * 336
        with Image.open(MEDIA / panel["asset"]) as picture:
            picture.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            left = x + (cell_width - picture.width) // 2
            top = y + (cell_height - picture.height) // 2
            img.paste(picture, (left, top))
        name = f"({panel['panel']}) {panel['label']}"
        label(draw, x + 4, y + 302, name, size=27, bold=True, anchor="lm")
        label(draw, x + cell_width - 3, y + 302, f"{panel['timestamp_s']:.2f} s",
              size=23, fill=NAVY, anchor="rm")
    save(img, "dataset_examples.png")


def boundary():
    img,d=canvas(425)
    d.rectangle((510,96,1003,339),fill=MINT,outline=TEAL,width=4)
    d.rectangle((470,74,550,361),fill=PALE)
    d.line((510,64,510,365), fill=TEAL, width=6)
    label(d,510,35,"Virtual fence edge",35,bold=True)
    for x,y,title in ((240,190,"Outside"),(510,237,"Edge band"),(800,277,"Inside")):
        d.ellipse((x-12,y-12,x+12,y+12),fill=NAVY)
        label(d,x,y-40,title,32,bold=True)
    label(d,525,402,"Points in the band contribute zero inside or outside votes.",27)
    save(img,"boundary.png")

def memory():
    img,d=canvas(375)
    l=237
    s=1.42
    before, after = M["seven_previous"], M["seven_updated"]
    def compressed_peak(run):
        return next(sample["peak_rss_mib"] for sample in run["sessions"]
                    if sample["session"] == "ir-peru-compressed")

    groups=[("All seven clips", before["peak_rss_mib"], after["peak_rss_mib"]),
            ("Compressed IR clip", compressed_peak(before), compressed_peak(after))]
    for i,(name,a,b) in enumerate(groups):
        y=56+130*i
        label(d,30,y,name,34,bold=True,anchor="lm")
        for j,(val,col) in enumerate([(a,LINE),(b,TEAL)]):
            top=y+30+34*j
            d.rectangle((l,top,l+int(s*val),top+24),fill=col)
            label(d,l+s*val+13,top+12,f"{val:.1f}",28,anchor="lm")
    d.rectangle((109,328,141,351),fill=LINE)
    label(d,153,340,"Previous",29,anchor="lm")
    d.rectangle((379,328,411,351),fill=TEAL)
    label(d,422,340,"Updated",29,anchor="lm")
    label(d,1005,340,"Peak RSS (MiB)",31,bold=True,anchor="rm")
    save(img,"memory.png")

def timeline():
    img,d=canvas(282)
    e=M["compressed_exit"]
    events=[("Entry confirmed",e["entry_source_s"]),("Reference exit",e["reference_first_outside_s"]),
            ("Alert recorded",e["alert_source_s"])]
    x_min, x_max = 178, 874
    first, last = events[0][1], events[-1][1]
    d.line((x_min,134,x_max,134),fill=LINE,width=6)
    for index,(name,time_s) in enumerate(events):
        x = x_min + (time_s - first) / (last - first) * (x_max - x_min)
        d.ellipse((x-11,123,x+11,145),fill=TEAL)
        if index == 1:
            label(d,x,178,f"{time_s:.2f} s",37,bold=True,fill=TEAL)
            label(d,x,217,name,31)
        else:
            label(d,x,38,f"{time_s:.2f} s",37,bold=True,fill=TEAL)
            label(d,x,82,name,31)
    label(d,243,224,f"Delay {e['delay_s']:.2f} s",33,bold=True)
    save(img,"compressed_timeline.png")

def main():
    FIG.mkdir(exist_ok=True)
    for draw in (architecture, exposure, dataset_examples, boundary, memory, timeline):
        draw()

if __name__ == "__main__":
    main()
