# Comments

Public comments use this order. The blank lines are part of the standard.

```
@brief <short_description>

<optional_extra_description>

@see ...

@param ...
@param ...

@return ...
```

`@see` sits under `@brief`, or under the longer description when one is
present. A by-value function that only redirects to a `_ptr` interface
uses `@see` for that link. The longer description belongs on the `_ptr`
comment, so the redirect does not need one.

Leave the extra description out when there is nothing to add. With more
than one parameter, keep the blank line after `@brief` and the blank line
before `@return`. `@see` uses the same spacing.

When there is only one parameter, or no parameters, and no extra
description, do not insert those blank lines:

```
@brief <short_description>
@see ...
@param ...
@return ...
```

When a comment has just one `@param` and `@return`, there must be no
blank line between them. That holds even when an extra description is
present:

```
@brief <short_description>

<optional_extra_description>

@see ...

@param ...
@return ...
```

A file block keeps `@file` and `@ingroup` with the brief. An extra
description still follows a blank line.
