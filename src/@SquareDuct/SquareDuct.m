classdef SquareDuct < handle
    % SquareDuct class
    % This is a class for fitting the mean flow inside a square duct.
    % The mean flow is fitted using basis splines, using a velocity-streamfunction formulation.
    properties
        h           (1,1) % half-width of the square duct
        x2vec       (1,:) % grid points in x2 direction
        x3vec       (1,:) % grid points in x3 direction
        knots       (1,:) % knot locations for basis splines, must be identical for x2 and x3 directions
        n_x         (1,1) % number of grid points in each direction

        splineorder (1,1) = 3;% order of basis splines
        n_knots     (1,1) % number of knots for basis splines
        n_basis     (1,1) % number of basis functions for fitting mean flow, equal to n_knots - splineorder - 1
        n_modes     (1,1) % number of modes for fitting mean flow 

        UWeights    (:,:) % weights for streamwise component of velocity field
        PhiWeights  (:,:) % weights for streamfunction field
    end

    methods
        function obj = SquareDuct(x, h, n_modes)
            arguments
                x       (1,:)   double {mustBeReal,mustBeNonempty,issorted(x,'strictascend')}
                h       (1,1)   double {mustBePositive}
                n_modes (1,1)   double {mustBePositive} = 2 
            end
            assert(all(x > 0) && all(x < h), 'x grid must be between 0 and half height h');

            % define coordinate axis and knot locations for basis splines
            obj.h       = h;
            obj.x2vec   = x;
            obj.x3vec   = x;
            obj.n_x     = length(x);
            % set up knot locations for basis splines
            k           = obj.splineorder+1;
            obj.knots   = augknt([0,x,h],k);
            obj.n_knots = length(obj.knots);
            obj.n_basis = obj.n_knots - k;
            obj.n_modes = n_modes;
        end
    end
end