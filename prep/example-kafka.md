# Kafka basics (example guide: replace with your own)

## Partitions, ordering and consumer groups
A topic is split into partitions; each partition is an ordered, append-only log stored on
brokers and replicated (replication factor, one leader, in-sync replicas). Ordering is only
guaranteed within a partition, so records that must stay ordered share a key, and the key's
hash picks the partition. Consumers in one group split the partitions between them: each
partition is read by exactly one consumer in the group, so the number of partitions caps the
group's parallelism. Offsets are committed per partition; a rebalance moves partitions when
consumers join or leave. Interviewers check: why more consumers than partitions doesn't help,
how hot keys cause skew, and what happens to ordering when you add partitions.

## Delivery guarantees and exactly-once
At-most-once commits offsets before processing; at-least-once commits after, so retries can
duplicate. Idempotent producers (enable.idempotence) remove duplicates from producer retries
using producer IDs and sequence numbers. Transactions let a consume-process-produce loop write
output records and consumer offsets atomically, giving exactly-once within Kafka when consumers
read with isolation.level=read_committed. Side effects outside Kafka (a database write, an API
call) still need idempotency keys or an outbox pattern. Interviewers check: the difference
between idempotence and transactions, and why exactly-once ends at the system boundary.
