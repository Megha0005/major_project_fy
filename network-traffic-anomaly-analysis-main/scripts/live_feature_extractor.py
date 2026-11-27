
"""
Experimental live flow feature extraction.

Converts NetworkFlow objects into the 13 raw
features used by the trained detection pipeline.

No dataset averages or attack-specific templates
are used.

Feature equivalence with UNSW-NB15 is not yet
established.
"""

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "dur",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sinpkt",
    "dinpkt",
    "smean",
    "dmean"
]

CATEGORICAL_FEATURES = [
    "proto",
    "service",
    "state"
]

RAW_FEATURES = (
    NUMERIC_FEATURES +
    CATEGORICAL_FEATURES
)


SERVICE_PORTS = {
    20: "ftp-data",
    21: "ftp",
    22: "ssh",
    25: "smtp",
    53: "dns",
    67: "dhcp",
    68: "dhcp",
    80: "http",
    110: "pop3",
    161: "snmp",
    162: "snmp",
    443: "ssl",
    1812: "radius",
    1813: "radius",
    6667: "irc",
    8080: "http"
}


def mean_packet_interval(timestamps):

    """Return mean packet interval in milliseconds."""

    if len(timestamps) < 2:
        return 0.0

    ordered = np.sort(
        np.asarray(
            timestamps,
            dtype=np.float64
        )
    )

    intervals = np.diff(ordered)

    return float(
        intervals.mean() * 1000.0
    )


def first_ttl(direction):

    if not direction.ttl_values:
        return 0

    return int(
        direction.ttl_values[0]
    )


def mean_packet_size(direction):

    if direction.packet_count == 0:
        return 0.0

    return float(
        direction.byte_count /
        direction.packet_count
    )


def infer_service(flow):

    """
    Approximate application service using ports.

    Port numbers do not prove application identity.
    """

    if flow.protocol == "udp":

        # Do not assume UDP/443 is TLS over TCP.

        allowed_ports = {
            53, 67, 68, 161, 162, 1812, 1813
        }

    else:

        allowed_ports = set(SERVICE_PORTS)

    for port in (
        flow.destination_port,
        flow.source_port
    ):

        if port in allowed_ports:

            return SERVICE_PORTS[port]

    return "-"


def infer_state(flow):

    """
    Experimental connection state approximation.

    Not an exact reproduction of Argus states.
    """

    forward_flags = flow.forward.tcp_flags
    reverse_flags = flow.reverse.tcp_flags

    flags = forward_flags | reverse_flags

    bidirectional = (
        flow.forward.packet_count > 0
        and
        flow.reverse.packet_count > 0
    )

    if flow.protocol == "tcp":

        if "R" in flags:
            return "RST"

        if (
            "F" in forward_flags
            and "F" in reverse_flags
        ):
            return "FIN"

        if bidirectional and "A" in flags:
            return "CON"

        if "S" in flags and not bidirectional:
            return "REQ"

        return "INT"

    if flow.protocol == "udp":

        if bidirectional:
            return "CON"

        return "INT"

    return "INT"


def extract_flow_features(flow):

    """Convert one observed flow into raw features."""

    if flow.total_packets <= 0:

        raise ValueError(
            "Cannot extract an empty flow."
        )

    duration = float(flow.duration)

    if duration > 0:

        rate = (
            flow.total_packets - 1
        ) / duration

    else:

        rate = 0.0

    features = {

        "dur": duration,

        "sbytes": flow.forward.byte_count,

        "dbytes": flow.reverse.byte_count,

        "rate": float(rate),

        "sttl": first_ttl(flow.forward),

        "dttl": first_ttl(flow.reverse),

        "sinpkt": mean_packet_interval(
            flow.forward.timestamps
        ),

        "dinpkt": mean_packet_interval(
            flow.reverse.timestamps
        ),

        "smean": mean_packet_size(
            flow.forward
        ),

        "dmean": mean_packet_size(
            flow.reverse
        ),

        "proto": flow.protocol,

        "service": infer_service(flow),

        "state": infer_state(flow)
    }

    values = np.asarray(

        [
            features[col]
            for col in NUMERIC_FEATURES
        ],

        dtype=np.float64
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite flow features."
        )

    if (values < 0).any():

        raise ValueError(
            "Negative flow features."
        )

    return features


def extract_flow_batch(flows):

    """Convert completed flows into a DataFrame."""

    records = [

        extract_flow_features(flow)

        for flow in flows
    ]

    return pd.DataFrame(

        records,

        columns=RAW_FEATURES
    )
