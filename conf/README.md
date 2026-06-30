# What is this for?

This folder should be used to store configuration files used by Kedro or by separate tools.

This file can be used to provide users with instructions for how to reproduce local configuration with their own credentials. You can edit the file however you like, but you may wish to retain the information below and add your own section in the [Instructions](#Instructions) section.

## Local configuration

The `local` folder should be used for configuration that is either user-specific (e.g. IDE configuration) or protected (e.g. security keys).

> *Note:* Please do not check in any local configuration to version control.

## Base configuration

The `base` folder is for shared configuration, such as non-sensitive and project-related configuration that may be shared across team members.

WARNING: Please do not put access credentials in the base configuration folder.

## Instructions

### Hopsworks credentials (optional feature-store path)

The feature-store pipeline runs against a **local parquet store by default**, so the
project is fully reproducible without any account. To use the **Hopsworks** feature
store instead, create `conf/local/credentials.yml` (gitignored — never committed):

```yaml
hopsworks:
  api_key: "<your key>"          # Hopsworks → Account Settings → API Keys
  project: "<your project name>"
```

`conf/local/credentials.yml` is ignored by `.gitignore` (both `conf/local/**` and
`conf/**/*credentials*`), so the secret stays off version control. A grader without
a key simply runs the local-parquet fallback. Do **not** put the key in
`conf/base/`, in `catalog.yml`, or hard-code it in any node.

## Need help?

[Find out more about configuration from the Kedro documentation](https://docs.kedro.org/en/stable/configure/configuration_basics/#configuration).
