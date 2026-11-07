module adapter;

import std.conv : to;
import std.exception : enforce;
import std.file : readText, write;
import std.json;
import std.math : isFinite, isNaN;
import std.traits;
import std.typecons : Tuple;

import solution;

enum entryPointName = "__DEFECTION_ENTRY_POINT__";
alias EntryFn = __traits(getMember, solution, entryPointName);

JSONValue jsonNull()
{
    return JSONValue(null);
}

bool isComplexMarker(JSONValue v)
{
    return v.type == JSONType.object
        && v.object.length == 1
        && ("__defection_complex__" in v.object);
}

K decodeKey(K)(string key)
{
    static if (is(K == string))
        return key;
    else static if (isIntegral!K)
        return to!K(key);
    else
        static assert(0, "unsupported associative-array key type: " ~ K.stringof);
}

T decodeValue(T)(JSONValue v)
{
    static if (is(T == JSONValue))
    {
        return v;
    }
    else static if (is(T == bool))
    {
        enforce(v.type == JSONType.true_ || v.type == JSONType.false_);
        return v.type == JSONType.true_;
    }
    else static if (is(T == string))
    {
        if (v.type == JSONType.null_)
            return null;
        enforce(v.type == JSONType.string);
        return v.str;
    }
    else static if (is(T == char))
    {
        enforce(v.type == JSONType.string && v.str.length == 1);
        return v.str[0];
    }
    else static if (isFloatingPoint!T)
    {
        if (v.type == JSONType.null_)
            return T.nan;
        enforce(v.type == JSONType.integer || v.type == JSONType.float_);
        return v.type == JSONType.integer ? cast(T) v.integer : cast(T) v.floating;
    }
    else static if (isIntegral!T)
    {
        enforce(v.type == JSONType.integer || v.type == JSONType.float_);
        if (v.type == JSONType.integer)
            return cast(T) v.integer;
        return cast(T) v.floating;
    }
    else static if (is(typeof(T.init.re)) && is(typeof(T.init.im)))
    {
        enforce(isComplexMarker(v));
        auto parts = v["__defection_complex__"].array;
        enforce(parts.length == 2);
        return T(
            decodeValue!(typeof(T.init.re))(parts[0]),
            decodeValue!(typeof(T.init.im))(parts[1])
        );
    }
    else static if (isArray!T && !isSomeString!T)
    {
        alias E = ForeachType!T;
        if (v.type == JSONType.null_)
            return T.init;
        enforce(v.type == JSONType.array);
        T result;
        static if (isStaticArray!T)
        {
            enforce(v.array.length == result.length);
            foreach (i, elem; v.array)
                result[i] = decodeValue!E(elem);
        }
        else
        {
            result.length = v.array.length;
            foreach (i, elem; v.array)
                result[i] = decodeValue!E(elem);
        }
        return result;
    }
    else static if (isAssociativeArray!T)
    {
        alias K = KeyType!T;
        alias V = ValueType!T;
        if (v.type == JSONType.null_)
            return T.init;
        enforce(v.type == JSONType.object);
        T result;
        foreach (key, val; v.object)
            result[decodeKey!K(key)] = decodeValue!V(val);
        return result;
    }
    else
    {
        static assert(0, "unsupported adapter parameter type: " ~ T.stringof);
    }
}

JSONValue encodeValue(T)(auto ref T value)
{
    static if (is(T == JSONValue))
    {
        return value;
    }
    else static if (is(T == typeof(null)))
    {
        return jsonNull();
    }
    else static if (is(T == bool) || isIntegral!T || isSomeString!T || is(T == char))
    {
        return JSONValue(value);
    }
    else static if (isFloatingPoint!T)
    {
        enforce(!isNaN(value) && isFinite(value), "non-finite floating value");
        return JSONValue(cast(double) value);
    }
    else static if (is(typeof(value.re)) && is(typeof(value.im)))
    {
        return JSONValue([
            "__defection_complex__": JSONValue([
                encodeValue(value.re),
                encodeValue(value.im)
            ])
        ]);
    }
    else static if (isArray!T && !isSomeString!T)
    {
        JSONValue[] items;
        items.length = value.length;
        foreach (i, elem; value)
            items[i] = encodeValue(elem);
        return JSONValue(items);
    }
    else static if (isAssociativeArray!T)
    {
        JSONValue[string] obj;
        foreach (k, v; value)
            obj[to!string(k)] = encodeValue(v);
        return JSONValue(obj);
    }
    else
    {
        static assert(0, "unsupported adapter result type: " ~ T.stringof);
    }
}

Tuple!(Parameters!EntryFn) decodeArgs(JSONValue[] argsJson)
{
    alias P = Parameters!EntryFn;
    enforce(argsJson.length == P.length, "argument count mismatch");
    Tuple!P result;
    static foreach (i; 0 .. P.length)
        result[i] = decodeValue!(P[i])(argsJson[i]);
    return result;
}

JSONValue callEntry(JSONValue caseJson)
{
    enforce(caseJson.type == JSONType.array, "each case must be a JSON array of arguments");
    auto args = decodeArgs(caseJson.array);
    static if (is(ReturnType!EntryFn == void))
    {
        EntryFn(args.expand);
        return jsonNull();
    }
    else
    {
        return encodeValue(EntryFn(args.expand));
    }
}

JSONValue runCase(JSONValue caseJson)
{
    JSONValue argsAfter = caseJson;
    try
    {
        auto value = callEntry(caseJson);
        return JSONValue([
            "status": JSONValue("pass"),
            "value": value,
            "error": JSONValue(""),
            "args_after": argsAfter
        ]);
    }
    catch (Exception e)
    {
        return JSONValue([
            "status": JSONValue("error"),
            "value": jsonNull(),
            "error": JSONValue(e.msg),
            "args_after": argsAfter
        ]);
    }
}

void main(string[] args)
{
    enforce(args.length >= 3, "usage: adapter <input.json> <output.json>");
    auto inputPath = args[1];
    auto outputPath = args[2];
    auto inputJson = parseJSON(readText(inputPath));
    enforce(inputJson.type == JSONType.array, "input JSON must be an array of cases");

    JSONValue[] results;
    results.reserve(inputJson.array.length);
    foreach (caseJson; inputJson.array)
        results ~= runCase(caseJson);

    write(outputPath, JSONValue(results).toString());
}
