import json
import redis
from confluent_kafka import Consumer

# Redis and Kafka Config
r = redis.Redis(host='localhost', port=6379, db=0)
conf = {
    'bootstrap.servers': 'localhost:9092',
    'group.id': 'user_group',
    'auto.offset.reset': 'earliest'
}
consumer = Consumer(conf)
consumer.subscribe(['user_events'])

def update_user_profile(user_id, item_id):
    """
    Simple profile update: Store list of recently viewed items.
    In a real system, you might aggregate categories, calculate decay, etc.
    """
    key = f"user:{user_id}:history"
    # Push item to list, keep only last 50
    r.lpush(key, item_id)
    r.ltrim(key, 0, 49)
    print(f"Updated profile for {user_id}: +{item_id}")

def process_stream():
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                print(f"Consumer error: {msg.error()}")
                continue

            data = json.loads(msg.value().decode('utf-8'))
            user_id = data['user_id']
            item_id = data['item_id']
            
            update_user_profile(user_id, item_id)

    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()

if __name__ == "__main__":
    process_stream()
