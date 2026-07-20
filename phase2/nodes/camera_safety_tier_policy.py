#!/usr/bin/env python3
import rospy
from std_msgs.msg import UInt32, Float32, Bool

# safety_action enum
# 0 = NONE
# 1 = LOG_ONLY
# 2 = SLOW_DOWN
# 3 = FALLBACK_CONSERVATIVE
# 4 = STOP

class SafetyTierPolicy:
    def __init__(self):
        self.level_topic = rospy.get_param("~alarm_level_topic", "/camera/alarm_level")

        # outputs
        self.pub_action = rospy.Publisher("/camera/safety_action", UInt32, queue_size=10)
        self.pub_speed_scale = rospy.Publisher("/camera/speed_scale", Float32, queue_size=10)
        self.pub_fallback = rospy.Publisher("/camera/fallback_request", Bool, queue_size=10)

        # policy knobs
        self.warn_speed_scale = float(rospy.get_param("~warn_speed_scale", 0.80))
        self.alert_speed_scale = float(rospy.get_param("~alert_speed_scale", 0.40))
        self.hard_speed_scale = float(rospy.get_param("~hard_speed_scale", 0.0))

        self.sub = rospy.Subscriber(self.level_topic, UInt32, self.on_level, queue_size=20)
        rospy.loginfo("camera_safety_tier_policy running")

    def on_level(self, msg: UInt32):
        lvl = int(msg.data)

        if lvl <= 0:
            action = 0
            speed = 1.0
            fallback = False
        elif lvl == 1:
            action = 1  # LOG_ONLY
            speed = self.warn_speed_scale
            fallback = False
        elif lvl == 2:
            action = 2  # SLOW_DOWN
            speed = self.alert_speed_scale
            fallback = True  # request conservative mode
        else:
            action = 4  # STOP
            speed = self.hard_speed_scale
            fallback = True

        self.pub_action.publish(UInt32(action))
        self.pub_speed_scale.publish(Float32(speed))
        self.pub_fallback.publish(Bool(fallback))

def main():
    rospy.init_node("camera_safety_tier_policy", anonymous=False)
    SafetyTierPolicy()
    rospy.spin()

if __name__ == "__main__":
    main()
