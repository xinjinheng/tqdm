import redis

try:
    r = redis.Redis(host='localhost', port=6379, db=0)
    r.ping()
    print('Redis server is running')
except Exception as e:
    print(f'Redis server is not running: {e}')