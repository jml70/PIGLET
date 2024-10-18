function fi = interp2periodic(x1, x2, f, x1i, x2i, varargin)
    % fi = interp2periodic(x1, x2, f, x1i, x2i, ...)
    % interpolate the field f(x1,x2) assuming periodicity in x2 direction
    %
    % Input:
    %   x1  (1,:)   
%     arguments
%         x1  (:,:)   double  {mustBeVector}
%         x2  (:,:)   double  {mustBeVector}
%         f   (:,:)   double
%         x1i (:,:)   double  {mustBeVector}
%         x2i (:,:)   double  {mustBeVector}
%         varargin
%     end

    %% extend f
    assert(issorted(x2, 'strictascend'), 'x2 must be strictly monotonic increasing')
    sz          = [length(x1) length(x2)];
    dx2         = mean(diff(x2));
    period      = dx2*sz(2);
    x2          = [x2(:); x2(1) + period];
    x2_origin   = x2(1);
    f           = cat(2, f, f(:,1));

    %% interpolate with interpn
    fi          = interpn(x1, x2, f, x1i, mod(x2i-x2_origin, period)+x2_origin, varargin{:});
end