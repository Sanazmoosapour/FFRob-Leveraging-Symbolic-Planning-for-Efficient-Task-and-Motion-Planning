FROM docker.arvancloud.ir/osrf/ros:humble-desktop-full

# Install TurtleBot3, TurtleBot3 Manipulation, Gazebo, Nav2, and MoveIt2 packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-turtlebot3 \
    ros-humble-turtlebot3-gazebo \
    ros-humble-turtlebot3-msgs \
    ros-humble-turtlebot3-teleop \
    ros-humble-turtlebot3-manipulation-description \
    ros-humble-turtlebot3-manipulation-gazebo \
    ros-humble-turtlebot3-manipulation-moveit-config \
    ros-humble-turtlebot3-manipulation-navigation2 \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-gazebo-plugins \
    ros-humble-nav2-bringup \
    ros-humble-navigation2 \
    ros-humble-moveit \
    python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

# Set default model for TurtleBot3 with Manipulation
ENV TURTLEBOT3_MODEL=waffle_pi
ENV ROS_DOMAIN_ID=30

# Source ROS 2 environment automatically
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "export TURTLEBOT3_MODEL=waffle_pi" >> /root/.bashrc && \
    echo "export ROS_DOMAIN_ID=30" >> /root/.bashrc

WORKDIR /root
