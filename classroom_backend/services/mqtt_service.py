"""
MQTT Service
============
Publishes appliance control messages to an MQTT broker.
Topics follow the pattern: classroom/zone/<ZONE>/<appliance>
Payload: "ON" or "OFF"

Install: pip install paho-mqtt
"""

from __future__ import annotations
import logging
import json

logger = logging.getLogger(__name__)

_mqtt_client = None


def _get_client(broker: str, port: int):
    global _mqtt_client
    if _mqtt_client is None:
        try:
            import paho.mqtt.client as mqtt
            client = mqtt.Client(client_id="classroom_backend")
            client.connect(broker, port, keepalive=60)
            client.loop_start()
            _mqtt_client = client
            logger.info("MQTT connected to %s:%d", broker, port)
        except ImportError:
            logger.warning("paho-mqtt not installed — MQTT disabled")
        except Exception as e:
            logger.error("MQTT connection failed: %s", e)
    return _mqtt_client


class MQTTService:

    def __init__(self, config):
        self.broker       = config.get("MQTT_BROKER", "localhost")
        self.port         = config.get("MQTT_PORT", 1883)
        self.topic_prefix = config.get("MQTT_TOPIC_PREFIX", "classroom/zone")

    def publish_zone(self, zone_label: str, zone_state):
        client = _get_client(self.broker, self.port)
        if client is None:
            return

        base = f"{self.topic_prefix}/{zone_label}"
        appliances = {
            "ac":    zone_state.ac_on,
            "fan":   zone_state.fan_on,
            "light": zone_state.light_on,
        }
        for appliance, is_on in appliances.items():
            topic   = f"{base}/{appliance}"
            payload = "ON" if is_on else "OFF"
            try:
                client.publish(topic, payload, qos=1, retain=True)
                logger.debug("MQTT publish %s → %s", topic, payload)
            except Exception as e:
                logger.error("MQTT publish error on %s: %s", topic, e)

    def publish_raw(self, topic: str, payload: dict):
        client = _get_client(self.broker, self.port)
        if client:
            client.publish(topic, json.dumps(payload), qos=1)