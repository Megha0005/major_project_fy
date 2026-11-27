
from scapy.all import (
    IP,
    IPv6,
    TCP,
    UDP,
    sniff,
    conf
)

from flow_tracker import FlowTracker


def test_bidirectional():

    tracker = FlowTracker()

    p1 = IP(
        src="192.0.2.1",
        dst="192.0.2.2",
        ttl=64
    ) / TCP(
        sport=51000,
        dport=443,
        flags="S"
    )

    p2 = IP(
        src="192.0.2.2",
        dst="192.0.2.1",
        ttl=128
    ) / TCP(
        sport=443,
        dport=51000,
        flags="SA"
    )

    p1.time = 100.0
    p2.time = 100.1

    tracker.process_packet(p1)
    tracker.process_packet(p2)

    assert len(tracker.flows) == 1

    flow = tracker.flush()[0]

    assert flow.forward.packet_count == 1
    assert flow.reverse.packet_count == 1

    assert flow.total_packets == 2

    assert flow.forward.ttl_values == [64]
    assert flow.reverse.ttl_values == [128]

    assert abs(flow.duration - 0.1) < 1e-6

    print("Bidirectional tracking: PASSED")


def test_ipv6():

    tracker = FlowTracker()

    packet = IPv6(
        src="2001:db8::1",
        dst="2001:db8::2",
        hlim=64
    ) / UDP(
        sport=51000,
        dport=53
    )

    tracker.process_packet(packet)

    flow = tracker.flush()[0]

    assert flow.ip_version == 6
    assert flow.protocol == "udp"
    assert flow.total_packets == 1

    print("IPv6 and UDP tracking: PASSED")


def test_timeout():

    tracker = FlowTracker(
        idle_timeout=15
    )

    packet = IP(
        src="192.0.2.1",
        dst="192.0.2.2"
    ) / TCP(
        sport=51000,
        dport=80
    )

    packet.time = 100.0

    tracker.process_packet(packet)

    completed = tracker.expire_flows(
        116.0
    )

    assert len(completed) == 1

    assert (
        completed[0].termination_reason
        == "idle_timeout"
    )

    assert len(tracker.flows) == 0

    print("Flow timeout handling: PASSED")


def test_live_capture():

    tracker = FlowTracker()

    completed = []

    def handle_packet(packet):

        completed.extend(
            tracker.process_packet(packet)
        )

    print("\nLIVE CAPTURE TEST")

    print("Interface:", conf.iface)

    print(
        "Capturing up to 200 packets "
        "for 30 seconds..."
    )

    print(
        "Browse a website to generate "
        "normal traffic."
    )

    sniff(

        iface=conf.iface,

        count=200,

        timeout=30,

        prn=handle_packet,

        store=False
    )

    completed.extend(
        tracker.flush()
    )

    stats = tracker.statistics()

    print("\nCAPTURE STATISTICS")

    for key, value in stats.items():

        print(f"{key}: {value}")

    print("\nSAMPLE FLOWS")

    for i, flow in enumerate(
        completed[:10], start=1
    ):

        print(f"\nFlow {i}")

        print("Protocol:", flow.protocol)
        print("IP version:", flow.ip_version)

        print(
            "Duration:",
            round(flow.duration, 6)
        )

        print(
            "Forward packets:",
            flow.forward.packet_count
        )

        print(
            "Reverse packets:",
            flow.reverse.packet_count
        )

        print("Total bytes:", flow.total_bytes)

        print(
            "Termination:",
            flow.termination_reason
        )

    assert stats["supported_packets"] > 0

    assert len(completed) > 0

    assert (

        sum(
            flow.total_packets
            for flow in completed
        )

        == stats["supported_packets"]
    )

    print("\nLive flow tracking: PASSED")
    print("Packet accounting: PASSED")


if __name__ == "__main__":

    print("FLOW TRACKER VERIFICATION\n")

    test_bidirectional()

    test_ipv6()

    test_timeout()

    test_live_capture()

    print("\nALL FLOW TRACKER TESTS PASSED")
