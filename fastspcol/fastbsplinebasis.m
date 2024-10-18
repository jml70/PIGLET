% B = bsplinebasis(knots,order,ts)
%
% Evaluate basis for a spline of given degree and knots, at a set of parameter
% values ts.
%
% Each column corresponds to a control point and each row corresponds to one
% parameter value such that, for a column vector of control points c, the
% spline can be evaluated as:
%
% s = B.c
%
% Matthew Chapman <contact@zmatt.net>, based on algorithm in
%    C code for An Introduction to NURBS, David F. Rogers, Section 3.5

function B = bsplinebasis(knots,order,ts)
nknots  = length(knots);
npoints = nknots-order;
B       = zeros(length(ts), npoints);
knots   = knots(:)';
ts      = ts(:);

searcht = ts;
% special case: if t is last knot, treat it as if it were
% in the previous span, otherwise it would not be in any
penultimate=find(knots < knots(end), 1, 'last');
searcht(ts==knots(end)) = knots(penultimate);

% calculate 1st order basis functions
% 1 if in knot span, 0 if not
B   = sparse(searcht >= knots(1,1:end-1) & searcht < knots(1,2:end));
if order<2
    return;
end

% calculate 2nd order basis functions
B   = (ts - knots(1,1:end-1))./(knots(1,2:end) - knots(1,1:end-1)) .* B ...
    + (knots(1,3:end) - ts)./(knots(1,3:end) - knots(1,1:end-2)) .* B(:,2:end);
if order<3
    return;
end

error('order %d not implemented', order)

end