function fi = interp1periodic(x1, f, x1i, varargin)
    % fi = interp2periodic(x1, f, x1i, ...)
    % interpolate the field f(x1) assuming periodicity in x1 direction
    %
    % Input:
    %   x1  (1,:)   

    %% extend f
    assert(issorted(x1, 'strictascend'), 'x1 must be strictly monotonic increasing')
    dx1         = mean(diff(x1));
    period      = dx1*sz(2);
    x1          = [x1(:); x1(1) + period];
    x1_origin   = x1(1);
    f           = cat(1, f, f(1,:,:,:,:,:,:,:,:));

    %% interpolate with interpn
    fi          = interp1(x1, f, mod(x1i-x1_origin, period), varargin{:});
end