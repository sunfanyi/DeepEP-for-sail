import json
import os
from pathlib import Path
import re
import subprocess
import sys

import review_automation as routing
from reviewer_api import GitHub
import reviewer_state

CHECK = 'DeepEP Review Gate'
REVIEW_TRIGGER = '.github/workflows/review-event.yml'
SOURCES = {
    '.github/workflows/review-routing.yml': {'pull_request_target', 'workflow_dispatch'},
    '.github/workflows/review-command.yml': {'pull_request_target'},
    REVIEW_TRIGGER: {'pull_request_review'},
}


def event_pr_number(run, repository, sources=SOURCES):
    if (run['repository']['full_name'] != repository
            or run['event'] not in sources.get(run['path'].split('@', 1)[0], set())):
        raise ValueError('Unexpected review workflow')
    match = re.fullmatch(r'DeepEP review for PR #([1-9][0-9]*)', run['display_title'])
    if not match:
        raise ValueError('Review workflow did not identify a PR')
    number = int(match[1])
    if run['pull_requests'] and not any(item['number'] == number for item in run['pull_requests']):
        raise ValueError('Review workflow title conflicts with its PR association')
    return number


def publish_status(api, sha, state, description):
    api.request('POST', f'/statuses/{sha}', {
        'context': CHECK, 'state': state, 'description': description,
        'target_url': f"https://github.com/{api.repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"})


def current_approvals(pr, reviews):
    decisions = {}
    for review in sorted(reviews, key=lambda item: (item.get('submitted_at') or '', item['id'])):
        if (review['user']['type'] == 'User'
                and review['state'] in {'APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'}):
            decisions[review['user']['id']] = review
    return {user_id for user_id, review in decisions.items()
            if user_id != pr['user']['id'] and review['state'] == 'APPROVED'
            and review['commit_id'] == pr['head']['sha']}


def module_approval(api, pr, modules, members, record, approvals):
    if record.get('pending_run_id'):
        return False, 'Invitation update incomplete; retry its routing run', set()
    classification = record['classification']
    if classification is None:
        return False, 'Waiting for module classification; rerun routing', set()
    proposal = routing.validate_classification(classification, pr, modules)
    defaults = routing.default_invitees(proposal['modules'], modules, record['reviewers'], pr['user']['id'])
    history = api.pages(f"/issues/{pr['number']}/timeline")
    required = routing.required_reviewers(pr, modules, history, defaults) & members
    if not required:
        return False, 'At least one invited module member other than the author must remain', set()
    affected = proposal['modules'] + proposal['additional_modules']
    author_is_maintainer = any(modules[module]['maintainer'] == pr['user']['id'] for module in affected)
    if not author_is_maintainer and not any(module['maintainer'] in required for module in modules.values()):
        return False, 'Invite a module Maintainer; only affected Maintainer authors are exempt', set()
    if len(required) < 2 and not author_is_maintainer:
        return False, 'Invite another listed module member; Reviewer authors are not exempt', set()
    missing = required - approvals
    if missing:
        return False, 'Awaiting approval: ' + ', '.join('@' + api.login(user_id) for user_id in sorted(missing)), missing
    return True, 'All required reviewers approved the current commit', set()


def verify_review_trigger(api, sha):
    trusted_blob = subprocess.check_output(['git', 'hash-object', REVIEW_TRIGGER], cwd=routing.ROOT, text=True).strip()
    workflows = api.request('GET', f'/contents/.github/workflows?ref={sha}')
    if not any(file['path'] == REVIEW_TRIGGER and file['type'] == 'file' and file['sha'] == trusted_blob
               for file in workflows):
        raise ValueError('PR must retain the trusted review notification workflow to refresh later verdicts')


def refresh(api, number):
    pr = api.request('GET', f'/pulls/{number}')
    if not routing.eligible_pr(api, pr):
        return
    sha = pr['head']['sha']
    status = next((item for item in api.pages(f'/commits/{sha}/statuses') if item['context'] == CHECK), {})
    if (status.get('state'), status.get('description')) in {
            ('pending', routing.UPDATE_PENDING), ('error', routing.UPDATE_FAILED)}:
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as output:
            output.write(f'PR #{number}: invitation update incomplete; rerun the linked routing workflow.\n')
        return
    publish_status(api, sha, 'pending', 'Checking required reviewers approvals')
    try:
        modules, _ = routing.load_config()
        record = reviewer_state.read_pr_assignment(api, number)
        approvals = current_approvals(pr, api.pages(f'/pulls/{number}/reviews'))
        ready, reason, missing = module_approval(api, pr, modules, routing.listed_members(modules), record, approvals)
        if ready:
            verify_review_trigger(api, sha)
        if routing.snapshot(api.request('GET', f'/pulls/{number}')) != routing.snapshot(pr):
            raise ValueError('PR changed while checking approvals; rerun the Gate')
        description = reason if len(reason) <= 140 else f'Awaiting {len(missing)} reviewers; see Details'
        publish_status(api, sha, 'success' if ready else 'pending', description)
        classification = record['classification']
        summary = f"### Review Gate · PR #{number}\n\n- Current HEAD: `{sha}`\n\n{reason}\n"
        if classification:
            summary += f"\n- Classified commit: `{classification['head_sha']}`\n"
            summary += '\nClassification reason: ' + routing.safe_text(classification['proposal']['reason']) + '\n'
        if record.get('pending_run_id'):
            summary += f"\n[Retry routing run](https://github.com/{api.repository}/actions/runs/{record['pending_run_id']})\n"
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as output:
            output.write(summary)
    except Exception:
        publish_status(api, sha, 'error', 'Could not verify module approvals; see Details')
        raise


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'refresh'
    if mode not in {'identify', 'refresh'}:
        raise ValueError('Use identify or refresh')
    repository = os.environ['GITHUB_REPOSITORY']
    event = json.loads(Path(os.environ['GITHUB_EVENT_PATH']).read_text())
    if os.environ['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        if os.environ['GITHUB_REF'] != 'refs/heads/main':
            raise ValueError('Gate refresh must run from main')
        number = int(event['inputs']['pr_number'])
        if number <= 0:
            raise ValueError('Invalid PR number')
    else:
        number = event_pr_number(event['workflow_run'], repository)
    if mode == 'identify':
        with open(os.environ['GITHUB_OUTPUT'], 'a') as output:
            output.write(f'pr_number={number}\n')
        return
    refresh(GitHub(repository, os.environ['GITHUB_TOKEN']), number)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
