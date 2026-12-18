import html
import textwrap

import cv2

IMAGE_TOPIC = '/ar/camera_view/image'
COMPRESSED_IMAGE_TOPIC = IMAGE_TOPIC + '/compressed'
HUD_TOPIC = '/ar/camera_view/status'
COMMAND_TOPIC = '/ar/camera_view/command'
IMAGE_DISPLAY = 'ar_rviz_overlay/CameraOverlay'
HUD_DISPLAY = 'rviz_2d_overlay_plugins/TextOverlay'

def add_displays(layout):
    displays = layout['Visualization Manager']['Displays']
    for plugin, name, topic in ((IMAGE_DISPLAY, 'Camera video', COMPRESSED_IMAGE_TOPIC), (HUD_DISPLAY, 'Camera localization status', HUD_TOPIC)):
        current = next((item for item in displays if item.get('Name') == name and item.get('Class') == plugin), None)
        if current is not None:
            if plugin == IMAGE_DISPLAY and current.get('Topic', {}).get('Value') == IMAGE_TOPIC:
                current['Topic']['Value'] = COMPRESSED_IMAGE_TOPIC
            continue
        displays.append({'Class': plugin, 'Name': name, 'Enabled': True, 'Value': True, 'Topic': {'Value': topic, 'Depth': 1, 'History Policy': 'Keep Last', 'Durability Policy': 'Volatile', 'Reliability Policy': 'Best Effort'}})

def build_image(bgr):
    from sensor_msgs.msg import Image
    height, width = bgr.shape[:2]
    return Image(height=height, width=width, encoding='bgr8', step=width * 3, data=bgr.tobytes())

def build_compressed_image(bgr):
    from sensor_msgs.msg import CompressedImage
    ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return CompressedImage(format='jpeg', data=encoded.tobytes()) if ok else None

def build_status(hud):
    from rviz_2d_overlay_msgs.msg import OverlayText
    from std_msgs.msg import ColorRGBA

    lines = []
    for text, (blue, green, red) in hud:
        for line in textwrap.wrap(text, width=36, subsequent_indent='  '):
            lines.append(f'<span style="color:#{red:02x}{green:02x}{blue:02x};">' f'{html.escape(line)}</span>')
    return OverlayText(action=OverlayText.ADD if lines else OverlayText.DELETE, width=940, height=24 + 54 * len(lines), horizontal_alignment=OverlayText.LEFT, vertical_alignment=OverlayText.TOP, horizontal_distance=12, vertical_distance=12, font='DejaVu Sans Mono', text_size=28.0, line_width=1, fg_color=ColorRGBA(r=0.9, g=0.95, b=1.0, a=1.0), bg_color=ColorRGBA(r=0.0, g=0.0, b=0.0, a=0.5), text='<br/>'.join(lines))
