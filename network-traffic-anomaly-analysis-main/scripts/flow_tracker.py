
"""
Bidirectional network flow tracking.

Supports IPv4, IPv6, TCP and UDP.

This module collects observed packet statistics.
It does not perform machine learning predictions.
"""

from dataclasses import dataclass, field

from scapy.all import IP, IPv6, TCP, UDP


@dataclass
class DirectionStats:

    packet_count: int = 0
    byte_count: int = 0

    ttl_values: list = field(default_factory=list)
    timestamps: list = field(default_factory=list)

    tcp_flags: set = field(default_factory=set)

    def update(self, timestamp, size, ttl, flags=""):

        self.packet_count += 1
        self.byte_count += size

        self.ttl_values.append(ttl)
        self.timestamps.append(timestamp)

        self.tcp_flags.update(flags)


@dataclass
class NetworkFlow:

    source_ip: str
    destination_ip: str

    source_port: int
    destination_port: int

    protocol: str
    ip_version: int

    start_time: float
    last_time: float

    forward: DirectionStats = field(
        default_factory=DirectionStats
    )

    reverse: DirectionStats = field(
        default_factory=DirectionStats
    )

    termination_reason: str = ""

    @property
    def duration(self):

        return max(
            0.0,
            self.last_time - self.start_time
        )

    @property
    def total_packets(self):

        return (
            self.forward.packet_count +
            self.reverse.packet_count
        )

    @property
    def total_bytes(self):

        return (
            self.forward.byte_count +
            self.reverse.byte_count
        )


class FlowTracker:

    def __init__(
        self,
        idle_timeout=15.0,
        active_timeout=120.0,
        max_flows=10000
    ):

        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.max_flows = max_flows

        self.flows = {}

        self.total_packets = 0
        self.supported_packets = 0
        self.skipped_packets = 0
        self.completed_flows = 0

    @staticmethod
    def extract_packet(packet):

        # IPv4 or IPv6 network layer.

        if IP in packet:

            network = packet[IP]

            # Skip fragmented IPv4 packets.

            if network.frag != 0 or int(network.flags) & 1:
                return None

            version = 4
            ttl = int(network.ttl)

        elif IPv6 in packet:

            network = packet[IPv6]

            if packet.haslayer("IPv6ExtHdrFragment"):
                return None

            version = 6
            ttl = int(network.hlim)

        else:

            return None

        # Transport layer.

        if TCP in network:

            transport = network[TCP]

            protocol = "tcp"
            flags = str(transport.flags)

        elif UDP in network:

            transport = network[UDP]

            protocol = "udp"
            flags = ""

        else:

            return None

        return {

            "source_ip": str(network.src),

            "destination_ip": str(network.dst),

            "source_port": int(transport.sport),

            "destination_port": int(transport.dport),

            "protocol": protocol,

            "ip_version": version,

            "timestamp": float(packet.time),

            "size": len(bytes(network)),

            "ttl": ttl,

            "flags": flags
        }

    @staticmethod
    def flow_key(data):

        source = (
            data["source_ip"],
            data["source_port"]
        )

        destination = (
            data["destination_ip"],
            data["destination_port"]
        )

        endpoints = tuple(
            sorted([source, destination])
        )

        return (
            data["ip_version"],
            data["protocol"],
            endpoints
        )

    def _finish_flow(self, key, reason):

        flow = self.flows.pop(key)

        flow.termination_reason = reason

        self.completed_flows += 1

        return flow

    def expire_flows(self, current_time):

        completed = []

        for key, flow in list(self.flows.items()):

            idle_time = (
                current_time - flow.last_time
            )

            active_time = (
                current_time - flow.start_time
            )

            if idle_time >= self.idle_timeout:

                completed.append(
                    self._finish_flow(
                        key,
                        "idle_timeout"
                    )
                )

            elif active_time >= self.active_timeout:

                completed.append(
                    self._finish_flow(
                        key,
                        "active_timeout"
                    )
                )

        return completed

    def process_packet(self, packet):

        self.total_packets += 1

        timestamp = float(packet.time)

        completed = self.expire_flows(
            timestamp
        )

        data = self.extract_packet(packet)

        if data is None:

            self.skipped_packets += 1

            return completed

        self.supported_packets += 1

        key = self.flow_key(data)

        # Create a new flow if necessary.

        if key not in self.flows:

            if len(self.flows) >= self.max_flows:

                oldest_key = min(

                    self.flows,

                    key=lambda k:
                        self.flows[k].last_time
                )

                completed.append(
                    self._finish_flow(
                        oldest_key,
                        "capacity_limit"
                    )
                )

            self.flows[key] = NetworkFlow(

                source_ip=data["source_ip"],

                destination_ip=data["destination_ip"],

                source_port=data["source_port"],

                destination_port=data["destination_port"],

                protocol=data["protocol"],

                ip_version=data["ip_version"],

                start_time=timestamp,

                last_time=timestamp
            )

        flow = self.flows[key]

        flow.start_time = min(
            flow.start_time,
            timestamp
        )

        flow.last_time = max(
            flow.last_time,
            timestamp
        )

        # Determine packet direction.

        is_forward = (

            data["source_ip"] == flow.source_ip

            and

            data["source_port"] == flow.source_port
        )

        direction = (

            flow.forward

            if is_forward

            else flow.reverse
        )

        direction.update(

            timestamp=data["timestamp"],

            size=data["size"],

            ttl=data["ttl"],

            flags=data["flags"]
        )

        # TCP reset terminates the connection.

        if (

            flow.protocol == "tcp"

            and "R" in data["flags"]
        ):

            completed.append(
                self._finish_flow(
                    key,
                    "tcp_reset"
                )
            )

        return completed

    def flush(self):

        """Finalize remaining flows at capture shutdown."""

        completed = []

        for key in list(self.flows):

            completed.append(
                self._finish_flow(
                    key,
                    "capture_ended"
                )
            )

        return completed

    def statistics(self):

        return {

            "total_packets": self.total_packets,

            "supported_packets": self.supported_packets,

            "skipped_packets": self.skipped_packets,

            "active_flows": len(self.flows),

            "completed_flows": self.completed_flows
        }
