from collections import Counter
import queue
import threading

from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image, Imu

VIDEO = {'color': 'bgr8', 'depth': '16UC1', 'infra1': 'mono8', 'infra2': 'mono8'}
MOTION = ('accel', 'gyro')

def make_message(stream, stamp_ns, frame_id, payload):
    if stream in VIDEO:
        height, width = payload.shape[:2]
        msg = Image(height=height, width=width, encoding=VIDEO[stream], is_bigendian=0, step=payload.strides[0], data=payload.tobytes())
    else:
        msg = Imu()
        msg.orientation_covariance[0] = -1.0
        vector = msg.linear_acceleration if stream == 'accel' else msg.angular_velocity
        vector.x, vector.y, vector.z = payload
        missing = msg.angular_velocity_covariance if stream == 'accel' else msg.linear_acceleration_covariance
        missing[0] = -1.0
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    msg.header.frame_id = frame_id
    return msg

class RawStreams:
    def __init__(self):
        self.queue = queue.Queue(maxsize=128)
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.dropped = Counter()
        self.sent = Counter()
        self.domains = {}
        self.error = None
        self.thread = None

    def submit(self, stream, stamp_ns, frame_id, payload, domain):
        self.domains.setdefault(stream, str(domain))
        if not self.ready.is_set() or self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait((stream, stamp_ns, frame_id, payload))
        except queue.Full:
            self.dropped[stream] += 1

    def start(self, node):
        qos = QoSProfile(depth=10)
        publishers = {s: node.create_publisher(Image, f'/ar/raw/{s}/image_raw', qos) for s in VIDEO}
        publishers.update({s: node.create_publisher(Imu, f'/ar/raw/{s}/sample', qos) for s in MOTION})
        self.thread = threading.Thread(target=self._publish, args=(publishers,), daemon=True)
        self.thread.start()
        self.ready.set()

    def _publish(self, publishers):
        try:
            while not self.stop_event.is_set() or not self.queue.empty():
                try:
                    stream, stamp, frame_id, payload = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                pub = publishers[stream]
                if pub.get_subscription_count():
                    pub.publish(make_message(stream, stamp, frame_id, payload))
                    self.sent[stream] += 1
        except Exception as error:
            self.error = str(error)
            self.stop_event.set()
            print(f'[raw topics] publisher stopped: {error}', flush=True)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        print(f'[raw topics] published={dict(self.sent)} queue drops={dict(self.dropped)}', flush=True)
