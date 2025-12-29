import json
import time
import random
from confluent_kafka import Producer

# Kafka Configuration
conf = {'bootstrap.servers': 'localhost:9092'}
producer = Producer(conf)
topic = 'user_events'

def delivery_report(err, msg):
    if err is not None:
        print(f'Message delivery failed: {err}')
    else:
        print(f'Message delivered to {msg.topic()} [{msg.partition()}]')

def simulate_events():
    user_ids = [f"user_{i}" for i in range(1000)]
    item_ids = [f"item_{i}" for i in range(100)]
    
    while True:
        event = {
            "user_id": random.choice(user_ids),
            "item_id": random.choice(item_ids),
            "timestamp": time.time(),
            "event_type": "view" # or click, purchase
        }
        
        producer.produce(topic, key=event["user_id"], value=json.dumps(event), callback=delivery_report)
        producer.flush(0.1)
        print(f"Sent: {event}")
        time.sleep(0.5) # Simulate latency

if __name__ == "__main__":
    simulate_events()
