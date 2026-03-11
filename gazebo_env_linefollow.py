import cv2
import gym
import math
import rospy
import roslaunch
import time
import numpy as np

from cv_bridge import CvBridge, CvBridgeError
from gym import utils, spaces
from gym_gazebo.envs import gazebo_env
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from sensor_msgs.msg import Image
from time import sleep

from gym.utils import seeding


class Gazebo_Linefollow_Env(gazebo_env.GazeboEnv):

    def __init__(self):
        # Launch the simulation with the given launchfile name
        LAUNCH_FILE = '/home/fizzer/enph353_gym-gazebo-noetic/gym_gazebo/envs/ros_ws/src/linefollow_ros/launch/linefollow_world.launch'
        gazebo_env.GazeboEnv.__init__(self, LAUNCH_FILE)
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy('/gazebo/reset_world', Empty)

        self.action_space = spaces.Discrete(3)  # F, L, R
        self.reward_range = (-np.inf, np.inf)
        self.episode_history = []

        self._seed()

        self.bridge = CvBridge()
        self.timeout = 0  # Used to keep track of images with no line detected

    def process_image(self, data):
        '''
            @brief Converts data into an opencv image and computes state
            @param data : Image data from ROS

            @retval (state, done)
        '''
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)
            return [0, 1, 0], False

        NUM_BINS = 3
        state = [0, 0, 0]
        done = False

        height, width, _ = cv_image.shape

        # Use bottom part of image for line following
        roi = cv_image[int(height * 0.6):height, :]

        # Convert to HSV and threshold for blue line
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        lower_blue = np.array([90, 80, 50])
        upper_blue = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        # Reduce noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        M = cv2.moments(mask)

        if M["m00"] > 0:
            # Found the line
            self.timeout = 0
            cx = int(M["m10"] / M["m00"])

            bin_width = width / NUM_BINS

            if cx < bin_width:
                state = [1, 0, 0]   # left
            elif cx < 2 * bin_width:
                state = [0, 1, 0]   # center
            else:
                state = [0, 0, 1]   # right
        else:
            # Line not detected this frame
            self.timeout += 1
            state = [0, 1, 0]  # neutral fallback

            # End episode if line is missing for more than 1 frame
            if self.timeout > 1:
                done = True

        return state, done

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except rospy.ServiceException:
            print("/gazebo/unpause_physics service call failed")

        self.episode_history.append(action)

        vel_cmd = Twist()

        if action == 0:  # FORWARD
            vel_cmd.linear.x = 0.4
            vel_cmd.angular.z = 0.0
        elif action == 1:  # LEFT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = 0.5
        elif action == 2:  # RIGHT
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = -0.5

        self.vel_pub.publish(vel_cmd)

        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw', Image, timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            self.pause()
        except rospy.ServiceException:
            print("/gazebo/pause_physics service call failed")

        state, done = self.process_image(data)

        # Reward based on whether action matches the line position
        if done:
            reward = -200
        else:
            if state == [0, 1, 0]:          # line centered
                if action == 0:             # FORWARD
                    reward = 5
                else:
                    reward = 1

            elif state == [1, 0, 0]:        # line on left
                if action == 1:             # LEFT
                    reward = 5
                elif action == 0:           # FORWARD
                    reward = 1
                else:                       # wrong direction
                    reward = -1

            elif state == [0, 0, 1]:        # line on right
                if action == 2:             # RIGHT
                    reward = 5
                elif action == 0:           # FORWARD
                    reward = 1
                else:                       # wrong direction
                    reward = -1

        return state, reward, done, {}

    def reset(self):
        print("Episode history: {}".format(self.episode_history))
        self.episode_history = []
        print("Resetting simulation...")

        # Reset simulation state
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            self.reset_proxy()
        except rospy.ServiceException:
            print("/gazebo/reset_simulation service call failed")

        # Unpause simulation to get observation
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except rospy.ServiceException:
            print("/gazebo/unpause_physics service call failed")

        # Read image data
        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw', Image, timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            self.pause()
        except rospy.ServiceException:
            print("/gazebo/pause_physics service call failed")

        self.timeout = 0
        state, done = self.process_image(data)

        return state
