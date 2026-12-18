std_msgs/Header header
bool live
bool active
bool rf_auto
string phase
string reason

bool pose_valid
float64 x_m
float64 y_m
float64 heading_rad

bool battery_simulated
float32 battery_percent

bool leg_active
bool approach
string from_waypoint
string to_waypoint
float64 from_x_m
float64 from_y_m
float64 to_x_m
float64 to_y_m

bool tracking_valid
float64 lateral_error_m
float64 heading_error_rad
float64 target_distance_m

bool speed_valid
float32 speed_mps
float32 commanded_speed_mps
