import json
import glob
import os

def merge_profiler_traces(trace_files, output_file):
    """
    Merge torch.profiler JSON trace files

    Args:
        trace_files: intput jason files
        output_file: output final json file
    """
    merged_events = []
    all_metadata = {}

    for i, trace_file in enumerate(trace_files):
        with open(trace_file, 'r') as f:
            data = json.load(f)

        # extract event data
        if isinstance(data, list):
            events = data
        elif isinstance(data, dict) and 'traceEvents' in data:
            events = data['traceEvents']
            # store meta data, only keep first file info
            if i == 0:
                all_metadata = {k: v for k, v in data.items() if k != 'traceEvents'}
        else:
            raise ValueError(f"Unknown trace format in {trace_file}")

        # add GPU tag for each event
        for event in events:
            if 'pid' in event:
                # mapping pid to unique pid
                event['pid'] = f"GPU_{i}_{event['pid']}"
            if 'name' in event:
                # append GPU tag before event name
                event['name'] = f"GPU{i}: {event['name']}"

        merged_events.extend(events)

    # construct final json structure
    if all_metadata:
        final_data = all_metadata
        final_data['traceEvents'] = merged_events
    else:
        final_data = merged_events

    # write into fianl json file
    with open(output_file, 'w') as f:
        json.dump(final_data, f, indent=2)

    print(f"Successfully merged {len(trace_files)} files into {output_file}")

trace_files = sorted(glob.glob('profiler_trace_rank*.json'))
merge_profiler_traces(trace_files, 'merged_profile.json')
