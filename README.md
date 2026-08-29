The code base in `lib/` holds the decentralized system implementation, and is sub-divided into components as follows.
* `dist_alg.py` contains the implementation of Byzantine attacks, and aggregators (e.g. IOS, SCC)
* `system.py` contains the Phase III simulation framework
* `classifier.py` contains the Phase II Byzantine binary classifier data-generation code and classifier fitting code

The decentralized machine learning system was tested on an $n=20$ node network. 
Running 6 aggregators on 5 communication graphs under 5 attacks on a virtual instance with the specs below took approximately 35 minutes.
instance-type: c7i.8xlarge
placement/availability-zone: eu-west-1a
ami-id: ami-04bc53b7a499f5d37
CPU(s):                                  32
Model name:                              Intel(R) Xeon(R) Platinum 8488C
Thread(s) per core:                      2
Core(s) per socket:                      16
Socket(s):                               1
L3 cache:                                105 MiB (1 instance)
NAME="Amazon Linux"
VERSION="2023"
6.18.39-79.141.amzn2023.x86_64
