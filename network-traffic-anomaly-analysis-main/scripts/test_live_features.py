
import numpy as np

from scapy.all import (
    IP,
    IPv6,
    TCP,
    UDP,
    sniff,
    conf
)

from flow_tracker import FlowTracker

from live_feature_extractor import (
    RAW_FEATURES,
    NUMERIC_FEATURES,
    extract_flow_features,
    extract_flow_batch
)


def test_known_flow():

    tracker = FlowTracker()

    packets = [

        IP(
            src="192.0.2.1",
            dst="192.0.2.2",
            ttl=64
        ) / TCP(
            sport=51000,
            dport=443,
            flags="S"
        ),

        IP(
            src="192.0.2.2",
            dst="192.0.2.1",
            ttl=128
        ) / TCP(
            sport=443,
            dport=51000,
            flags="SA"
        ),

        IP(
            src="192.0.2.1",
            dst="192.0.2.2",
            ttl=64
        ) / TCP(
            sport=51000,
            dport=443,
            flags="A"
        )
    ]

    timestamps = [
        100.0,
        100.1,
        100.2
    ]

    for packet, timestamp in zip(
        packets,
        timestamps
    ):

        packet.time = timestamp

        tracker.process_packet(packet)

    flow = tracker.flush()[0]

    features = extract_flow_features(flow)

    assert np.isclose(
        features["dur"], 0.2
    )

    assert features["sbytes"] == 80
    assert features["dbytes"] == 40

    assert np.isclose(
        features["rate"], 10.0
    )

    assert features["sttl"] == 64
    assert features["dttl"] == 128

    assert np.isclose(
        features["sinpkt"], 200.0
    )

    assert features["dinpkt"] == 0.0

    assert features["smean"] == 40.0
    assert features["dmean"] == 40.0

    assert features["proto"] == "tcp"
    assert features["service"] == "ssl"
    assert features["state"] == "CON"

    print("Known flow feature calculations: PASSED")

    print("\nSYNTHETIC FLOW FEATURES")

    for key, value in features.items():

        print(f"{key}: {value}")


def test_single_packet():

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

    features = extract_flow_features(flow)

    assert features["dur"] == 0.0
    assert features["rate"] == 0.0

    assert features["dbytes"] == 0
    assert features["dttl"] == 0

    assert features["sinpkt"] == 0.0
    assert features["dinpkt"] == 0.0

    assert features["dmean"] == 0.0

    assert features["proto"] == "udp"
    assert features["service"] == "dns"
    assert features["state"] == "INT"

    print("\nSingle-packet edge case: PASSED")


def test_live_features():

    tracker = FlowTracker()

    completed = []

    def handle_packet(packet):

        completed.extend(
            tracker.process_packet(packet)
        )

    print("\nLIVE FEATURE EXTRACTION TEST")

    print("Interface:", conf.iface)

    print(
        "Capturing up to 500 packets "
        "for 45 seconds..."
    )

    print(
        "Browse websites to generate traffic."
    )

    sniff(

        iface=conf.iface,

        count=500,

        timeout=45,

        prn=handle_packet,

        store=False
    )

    completed.extend(
        tracker.flush()
    )

    assert len(completed) > 0

    df = extract_flow_batch(completed)

    assert list(df.columns) == RAW_FEATURES

    assert df.shape[1] == 13

    assert len(df) == len(completed)

    numeric = df[
        NUMERIC_FEATURES
    ].to_numpy(dtype=float)

    assert np.isfinite(numeric).all()

    assert (numeric >= 0).all()

    print("\nCAPTURE STATISTICS")

    for key, value in tracker.statistics().items():

        print(f"{key}: {value}")

    print("\nFEATURE DATASET")

    print("Shape:", df.shape)

    print("Missing values:", df.isna().sum().sum())

    print("\nSAMPLE FEATURE RECORDS")

    print(
        df.head(10).to_string(index=False)
    )

    print("\nNUMERIC FEATURE SUMMARY")

    print(
        df[NUMERIC_FEATURES]
        .describe()
        .round(4)
        .to_string()
    )

    for col in ["proto", "service", "state"]:

        print(f"\n{col.upper()} DISTRIBUTION")

        print(
            df[col].value_counts().to_string()
        )

    print("\nFeature schema: PASSED")
    print("Finite numeric values: PASSED")
    print("Non-negative numeric values: PASSED")
    print("Live feature extraction: PASSED")


if __name__ == "__main__":

    print("LIVE FEATURE VERIFICATION\n")

    test_known_flow()

    test_single_packet()

    test_live_features()

    print("\nALL LIVE FEATURE TESTS PASSED")

    print(
        "Dataset feature compatibility "
        "validation is still pending."
    )
